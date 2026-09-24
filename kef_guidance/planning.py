"""Automatic architecture routing and prediction-space guidance arithmetic."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from .artifacts import FAMILY_CONTRACTS, GuidanceArtifact, validate_artifact
from .errors import GuidanceError


@dataclass(frozen=True)
class ModelIdentity:
    family: str
    variant: str | None
    model_class: str
    architecture_signature: str
    verification_status: str
    evidence: tuple[str, ...] = ()
    provenance: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class AdapterProfile:
    family: str
    requires_variant: bool = False
    supports_negative: bool = True
    runtime_available: bool = True
    # Image qualification is separate from an implemented runtime adapter.
    runtime_qualified: bool = False


_PROFILES = {family: AdapterProfile(family) for family in FAMILY_CONTRACTS}
_PROVENANCE_KEYS = (
    "model_id",
    "model_revision",
    "text_encoder_revision",
    "tokenizer_revision",
    "adapter_revision",
    "model_identity",
)


def _get(config, key, default=None):
    if isinstance(config, Mapping):
        return config.get(key, default)
    # ComfyUI BASE.__getattr__ logs warnings for absent optional fields.
    missing = object()
    if inspect.getattr_static(config, key, missing) is missing:
        return default
    return getattr(config, key)


def _unwrap(model):
    seen = set()
    while id(model) not in seen:
        seen.add(id(model))
        if getattr(model, "model_config", None) is not None:
            return model
        child = getattr(model, "model", None)
        if child is None:
            return model
        model = child
    raise GuidanceError("KEF_MODEL_UNSUPPORTED", "MODEL contains a cyclic wrapper.")


def resolve_model_identity(model: Any) -> ModelIdentity:
    """Use ComfyUI's detected architecture, never filenames or class substrings.

    Standard loaders do not identify same-architecture distilled checkpoints.
    Such models use the common endpoint, without claiming a verified variant.
    """
    raw = _unwrap(model)
    config = getattr(raw, "model_config", None)
    if config is None:
        config = getattr(raw, "config", {})
    unet = _get(config, "unet_config", {})
    image_model = _get(unet, "image_model")
    family = None
    evidence = []
    if image_model is not None:
        if not isinstance(image_model, str):
            raise GuidanceError(
                "KEF_MODEL_UNSUPPORTED", "MODEL architecture name must be a string."
            )
        family = {
            "qwen_image": "qwen-image",
            "qwen_image21": "qwen-image-2.1",
            "krea2": "krea2",
            "anima": "anima",
        }.get(image_model)
        if (
            image_model == "lumina2"
            and _get(unet, "dim") == 3840
            and _get(unet, "cap_feat_dim") == 2560
        ):
            family = "z-image"
        if image_model == "flux2" and _get(unet, "context_in_dim") == 12288:
            family = "flux2-klein-9b"
        if family == "krea2" and (_get(unet, "txtlayers") != 12 or _get(unet, "txtdim") != 2560):
            family = None
        if family is None:
            raise GuidanceError(
                "KEF_MODEL_UNSUPPORTED",
                "This detected architecture has no KEF adapter.",
                actual=image_model,
                fix="Use Qwen Image, Qwen Image 2.1, Krea 2, Klein 9B, Z Image, or Anima.",
            )
        evidence.append("model_config.unet_config")
    declared = _get(config, "kef_family") or _get(config, "family")
    if family and declared and declared != family:
        raise GuidanceError(
            "KEF_MODEL_UNSUPPORTED",
            "Loader metadata conflicts with the detected architecture.",
        )
    family = family or declared
    if not isinstance(family, str) or family not in _PROFILES:
        raise GuidanceError(
            "KEF_MODEL_UNSUPPORTED",
            "MODEL has no supported architecture configuration.",
            actual=type(raw).__name__,
            fix="Connect a native ComfyUI MODEL loader and update ComfyUI.",
        )
    if not evidence:
        evidence.append("explicit-loader-family")
    variant = _get(config, "kef_variant") or _get(config, "variant")
    if variant is not None and (not isinstance(variant, str) or not variant.strip()):
        raise GuidanceError("KEF_MODEL_AMBIGUOUS", "Loader variant must be a nonempty string.")
    provenance = tuple(
        (key, str(_get(config, key))) for key in _PROVENANCE_KEYS if _get(config, key)
    )
    return ModelIdentity(
        family,
        variant,
        type(raw).__name__,
        str(image_model or family),
        "architecture-verified" if image_model else "loader-declared",
        tuple(evidence),
        provenance,
    )


def get_adapter(identity_or_family: ModelIdentity | str) -> AdapterProfile:
    identity = identity_or_family if isinstance(identity_or_family, ModelIdentity) else None
    family = identity.family if identity else identity_or_family
    if family not in _PROFILES:
        raise GuidanceError("KEF_MODEL_UNSUPPORTED", "No KEF adapter is registered for this model.")
    profile = _PROFILES[family]
    if (
        identity
        and identity.variant
        and identity.variant.lower() in {"turbo", "distilled", "klein-9b"}
    ):
        profile = replace(profile, supports_negative=False)
    return profile


def nonnegative(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GuidanceError(
            "KEF_CONTROLS_INVALID", f"{name} must be a finite nonnegative number."
        ) from exc
    if isinstance(value, bool) or not math.isfinite(number) or number < 0:
        raise GuidanceError("KEF_CONTROLS_INVALID", f"{name} must be a finite nonnegative number.")
    return number


@dataclass(frozen=True)
class StackEntry:
    artifact: GuidanceArtifact
    strength: float = 1.0
    slot: int | None = None


@dataclass(frozen=True)
class GuidanceStack:
    entries: tuple[StackEntry, ...]

    def __init__(self, entries=()):
        object.__setattr__(self, "entries", tuple(entries))


@dataclass(frozen=True)
class PredictionBranch:
    key: str
    coefficient: float
    artifact: GuidanceArtifact | None = None


@dataclass(frozen=True)
class GuidancePlan:
    identity: ModelIdentity
    text_cfg: float
    gain: float
    weights: tuple[float, ...]
    branches: tuple[PredictionBranch, ...]
    negative_active: bool
    mix_mode: str
    warnings: tuple[str, ...] = ()
    entries: tuple[StackEntry, ...] = ()

    def compose(self, predictions: dict[str, Any]):
        """Accumulate deltas in FP32 (or FP64), preserving exact single endpoints."""
        import torch

        for branch in self.branches:
            if branch.key not in predictions:
                raise KeyError(f"Missing prediction branch: {branch.key}")
        reference = predictions[self.branches[0].key]
        if len(self.branches) == 1:
            return reference
        if not isinstance(reference, torch.Tensor):
            return sum(predictions[b.key] * b.coefficient for b in self.branches)
        dtype = torch.float64 if reference.dtype == torch.float64 else torch.float32
        base = reference.to(dtype=dtype)
        output = base.clone()
        # Coefficients sum to one; accumulating differences avoids cancellation.
        for branch in self.branches[1:]:
            prediction = predictions[branch.key]
            if prediction.shape != reference.shape or prediction.device != reference.device:
                raise ValueError("Prediction branches must have identical shapes and devices.")
            output.add_(prediction.to(dtype=dtype) - base, alpha=branch.coefficient)
        return output.to(dtype=reference.dtype)

    def report(self):
        return {
            "model": {
                "family": self.identity.family,
                "variant": self.identity.variant or "unknown",
                "verification_status": self.identity.verification_status,
                "evidence": list(self.identity.evidence),
            },
            "runtime": "implemented; GPU image qualification pending",
            "text_cfg": self.text_cfg,
            "gain": self.gain,
            "weights": list(self.weights),
            "mix_mode": self.mix_mode,
            "negative_active": self.negative_active,
            "prediction_branch_count": len(self.branches),
            "embeddings": [
                {
                    "slot": entry.slot,
                    "source_name": entry.artifact.source_name,
                    "sha256": entry.artifact.sha256,
                    "family": entry.artifact.family,
                    "strength": float(entry.strength),
                    "num_tokens": entry.artifact.num_tokens,
                }
                for entry in self.entries
            ],
            "branches": [
                {
                    "key": b.key,
                    "coefficient": b.coefficient,
                    "artifact": b.artifact.source_name if b.artifact else None,
                    "sha256": b.artifact.sha256 if b.artifact else None,
                }
                for b in self.branches
            ],
            "warnings": list(self.warnings),
        }

    to_dict = report


def plan_guidance(
    identity: ModelIdentity,
    stack: GuidanceStack,
    *,
    text_cfg=1.0,
    mix_mode="Independent",
    gain_mode="Auto",
    concept_gain=1.0,
    negative_connected=False,
    require_runtime=False,
) -> GuidancePlan:
    profile = get_adapter(identity)
    if require_runtime and not profile.runtime_available:
        raise GuidanceError(
            "KEF_RUNTIME_UNAVAILABLE", "This adapter is unavailable in this release."
        )
    if mix_mode not in ("Independent", "Style blend") or gain_mode not in (
        "Auto",
        "Custom",
    ):
        raise GuidanceError("KEF_CONTROLS_INVALID", "Use a listed mix mode and gain mode.")
    cfg = nonnegative(text_cfg, "Text CFG")
    custom = nonnegative(concept_gain, "Concept gain")
    if not profile.supports_negative and (negative_connected or cfg != 1):
        raise GuidanceError(
            "KEF_NEGATIVE_UNSUPPORTED",
            "This declared distilled profile requires CFG 1 with no negative conditioning.",
            fix="Disconnect negative and use CFG 1.",
        )
    if cfg != 1 and not negative_connected:
        raise GuidanceError(
            "KEF_NEGATIVE_REQUIRED",
            "CFG differs from 1 but negative conditioning is not connected.",
            fix="Connect a normal or empty negative encoding, or use CFG 1.",
        )
    if not isinstance(stack, GuidanceStack):
        raise GuidanceError("KEF_ARTIFACT_INVALID", "Connect a KEF Embedding Stack to stack.")
    warnings = []
    if identity.variant is None:
        warnings.append(
            "Checkpoint variant is unknown. Using the common endpoint; no variant-specific gain is inferred."
        )
    if negative_connected and cfg == 1:
        warnings.append("Negative conditioning is connected but inactive at text_cfg=1.")
    provenance = dict(identity.provenance)
    active = []
    for entry in stack.entries:
        if not isinstance(entry, StackEntry) or not isinstance(entry.artifact, GuidanceArtifact):
            raise GuidanceError(
                "KEF_ARTIFACT_INVALID",
                "Stack entries must contain loaded KEF artifacts.",
            )
        validate_artifact(entry.artifact)
        if entry.artifact.family != identity.family:
            raise GuidanceError(
                "KEF_EMBEDDING_MODEL_MISMATCH",
                f"Slot {entry.slot or '?'} is {entry.artifact.family}, but MODEL is {identity.family}.",
                fix="Load an embedding trained for the detected model family.",
                slot=entry.slot,
            )
        for key in _PROVENANCE_KEYS + ("variant",):
            expected = entry.artifact.metadata.get(key)
            actual = identity.variant if key == "variant" else provenance.get(key)
            if expected is not None and actual is not None and str(expected) != str(actual):
                raise GuidanceError(
                    "KEF_EMBEDDING_MODEL_MISMATCH",
                    f"Slot {entry.slot or '?'} has a different {key}.",
                    fix="Use the model/encoder revision this embedding was trained for.",
                    field=key,
                )
        strength = nonnegative(entry.strength, f"Slot {entry.slot or '?'} strength")
        if strength:
            active.append((entry, strength))
    if stack.entries:
        warnings.append(
            "Tensor contracts are checked. Checkpoint/encoder identities are compared only when the loader supplies them; image quality is unverified."
        )
    weights = [strength for _, strength in active]
    if mix_mode == "Style blend" and weights:
        maximum = max(weights)
        scaled = [weight / maximum for weight in weights]
        total = math.fsum(scaled)
        weights = [weight / total for weight in scaled]
    gain = cfg if gain_mode == "Auto" else custom
    try:
        coefficients = [gain * weight for weight in weights]
        total_gain = gain if mix_mode == "Style blend" and weights else math.fsum(coefficients)
        terms = [
            PredictionBranch("negative", 1 - cfg),
            PredictionBranch("text", cfg - total_gain),
        ]
        for i, ((entry, _), coefficient) in enumerate(zip(active, coefficients, strict=True), 1):
            # A repeated file/endpoint needs only one prediction.
            for j, branch in enumerate(terms):
                if branch.artifact is not None and branch.artifact.sha256 == entry.artifact.sha256:
                    terms[j] = replace(
                        branch, coefficient=math.fsum((branch.coefficient, coefficient))
                    )
                    break
            else:
                terms.append(PredictionBranch(f"concept_{i}", coefficient, entry.artifact))
        if not all(
            math.isfinite(branch.coefficient) and abs(branch.coefficient) <= 3.402823466e38
            for branch in terms
        ):
            raise OverflowError
    except OverflowError as exc:
        raise GuidanceError(
            "KEF_CONTROLS_INVALID",
            "Combined gains overflow. Reduce the strengths or gain.",
        ) from exc
    # Exact zeros only: small intentional strengths must not disappear.
    branches = tuple(branch for branch in terms if branch.coefficient != 0)
    return GuidancePlan(
        identity,
        cfg,
        gain,
        tuple(weights),
        branches,
        bool(negative_connected and cfg != 1),
        mix_mode,
        tuple(warnings),
        stack.entries,
    )
