"""Automatic architecture routing and prediction-space guidance arithmetic."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .artifacts import FAMILY_CONTRACTS, GuidanceArtifact, resolve_artifact, validate_artifact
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
    runtime_qualified: bool = True


_PROFILES = {family: AdapterProfile(family) for family in FAMILY_CONTRACTS}
_PROVENANCE_KEYS = (
    "model_id",
    "model_revision",
    "text_encoder_revision",
    "tokenizer_revision",
    "adapter_revision",
    "model_identity",
)
_Z_IMAGE_BASE_MODEL_IDS = frozenset({"Tongyi-MAI/Z-Image", "Comfy-Org/z_image"})
_Z_IMAGE_TURBO_MODEL_IDS = frozenset({"Tongyi-MAI/Z-Image-Turbo", "Comfy-Org/z_image_turbo"})


def _get(config, key, default=None):
    if isinstance(config, Mapping):
        return config.get(key, default)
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
    raise GuidanceError("DSCI_MODEL_UNSUPPORTED", "MODEL contains a cyclic wrapper.")


def resolve_model_identity(model: Any) -> ModelIdentity:
    """Use ComfyUI's detected architecture, never filenames or class substrings."""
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
                "DSCI_MODEL_UNSUPPORTED", "MODEL architecture name must be a string."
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
                "DSCI_MODEL_UNSUPPORTED",
                "This detected architecture has no DSCI adapter.",
                actual=image_model,
                fix="Use Qwen Image, Qwen Image 2.1, Krea 2, Klein 9B, Z Image, or Anima.",
            )
        evidence.append("model_config.unet_config")
    declared = _get(config, "dsci_family") or _get(config, "kef_family") or _get(config, "family")
    if family and declared and declared != family:
        raise GuidanceError(
            "DSCI_MODEL_UNSUPPORTED",
            "Loader metadata conflicts with the detected architecture.",
        )
    family = family or declared
    if not isinstance(family, str) or family not in _PROFILES:
        raise GuidanceError(
            "DSCI_MODEL_UNSUPPORTED",
            "MODEL has no supported architecture configuration.",
            actual=type(raw).__name__,
            fix="Connect a native ComfyUI MODEL loader and update ComfyUI.",
        )
    if not evidence:
        evidence.append("explicit-loader-family")
    variant = _get(config, "dsci_variant") or _get(config, "kef_variant") or _get(config, "variant")
    if variant is not None and (not isinstance(variant, str) or not variant.strip()):
        raise GuidanceError("DSCI_MODEL_AMBIGUOUS", "Loader variant must be a nonempty string.")
    provenance_items = [
        (key, str(_get(config, key))) for key in _PROVENANCE_KEYS if _get(config, key)
    ]
    if family == "z-image":
        object_patches = getattr(model, "object_patches", None)
        if isinstance(object_patches, Mapping) and "model_sampling" in object_patches:
            shift = getattr(object_patches["model_sampling"], "shift", None)
            if (
                isinstance(shift, (int, float))
                and not isinstance(shift, bool)
                and math.isfinite(float(shift))
            ):
                provenance_items.append(("sampling_shift", str(float(shift))))
        cached_init = getattr(model, "cached_patcher_init", None)
        if (
            isinstance(cached_init, tuple)
            and len(cached_init) >= 2
            and isinstance(cached_init[1], tuple)
            and cached_init[1]
            and isinstance(cached_init[1][0], (str, Path))
        ):
            stem = Path(cached_init[1][0]).stem.lower()
            if "turbo" in stem:
                provenance_items.append(("checkpoint_hint", "turbo"))
            elif "base" in stem:
                provenance_items.append(("checkpoint_hint", "base"))
    return ModelIdentity(
        family,
        variant,
        type(raw).__name__,
        str(image_model or family),
        "architecture-verified" if image_model else "loader-declared",
        tuple(evidence),
        tuple(provenance_items),
    )


def _is_z_image_base_artifact(artifact: GuidanceArtifact) -> bool:
    if artifact.family != "z-image":
        return False
    meta = artifact.metadata
    return (
        meta.get("model_id") in _Z_IMAGE_BASE_MODEL_IDS
        or (meta.get("variant") or "").lower() == "base"
        or (meta.get("model") or "").lower() == "z-image-base"
    )


def _is_z_image_turbo_target(
    identity: ModelIdentity, provenance: Mapping[str, str], cfg: float
) -> bool:
    if identity.family != "z-image":
        return False
    variant = (identity.variant or "").lower()
    if variant == "base":
        return False
    model_id = provenance.get("model_id")
    if model_id in _Z_IMAGE_BASE_MODEL_IDS:
        return False
    if variant == "turbo" or model_id in _Z_IMAGE_TURBO_MODEL_IDS:
        return True
    hint = provenance.get("checkpoint_hint")
    if hint == "base":
        return False
    if hint == "turbo":
        return True
    shift = provenance.get("sampling_shift")
    if shift is not None and cfg == 1.0:
        try:
            return float(shift) <= 3.5
        except ValueError:
            return False
    return False


def get_adapter(identity_or_family: ModelIdentity | str) -> AdapterProfile:
    identity = identity_or_family if isinstance(identity_or_family, ModelIdentity) else None
    family = identity.family if identity else identity_or_family
    if family not in _PROFILES:
        raise GuidanceError(
            "DSCI_MODEL_UNSUPPORTED", "No DSCI adapter is registered for this model."
        )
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
            "DSCI_CONTROLS_INVALID", f"{name} must be a finite nonnegative number."
        ) from exc
    if isinstance(value, bool) or not math.isfinite(number) or number < 0:
        raise GuidanceError("DSCI_CONTROLS_INVALID", f"{name} must be a finite nonnegative number.")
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
    token_strength: float = 1.0

    @property
    def qwen21_token_strength(self) -> float:
        return self.token_strength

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
            "runtime": "ready",
            "text_cfg": self.text_cfg,
            "token_strength": self.token_strength,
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
                    "lineage": entry.artifact.metadata.get("lineage"),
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
    token_strength=1.0,
    qwen21_token_strength=None,
    declared_model_id=None,
    authorized_transfer=None,
) -> GuidancePlan:
    del authorized_transfer
    profile = get_adapter(identity)
    if require_runtime and not profile.runtime_available:
        raise GuidanceError(
            "DSCI_RUNTIME_UNAVAILABLE", "This adapter is unavailable in this release."
        )
    if mix_mode not in ("Independent", "Style blend") or gain_mode not in (
        "Auto",
        "Custom",
    ):
        raise GuidanceError("DSCI_CONTROLS_INVALID", "Use a listed mix mode and gain mode.")
    cfg = nonnegative(text_cfg, "Text CFG")
    custom = nonnegative(concept_gain, "Concept gain")
    raw_token_strength = token_strength if qwen21_token_strength is None else qwen21_token_strength
    strength_value = nonnegative(raw_token_strength, "Token strength")
    if strength_value > 1:
        raise GuidanceError("DSCI_CONTROLS_INVALID", "Token strength must be in [0, 1].")
    if not profile.supports_negative and (negative_connected or cfg != 1):
        raise GuidanceError(
            "DSCI_NEGATIVE_UNSUPPORTED",
            "This declared distilled profile requires CFG 1 with no negative conditioning.",
            fix="Disconnect negative and use CFG 1.",
        )
    if cfg != 1 and not negative_connected:
        raise GuidanceError(
            "DSCI_NEGATIVE_REQUIRED",
            "CFG differs from 1 but negative conditioning is not connected.",
            fix="Connect a normal or empty negative encoding, or use CFG 1.",
        )
    if not isinstance(stack, GuidanceStack):
        raise GuidanceError(
            "DSCI_ARTIFACT_INVALID", "Connect a loaded embedding or an embedding stack."
        )
    provenance = dict(identity.provenance)
    if isinstance(declared_model_id, str) and declared_model_id.strip():
        provenance.setdefault("model_id", declared_model_id.strip())
    warnings = []
    if negative_connected and cfg == 1:
        warnings.append("Negative conditioning is connected but inactive at text_cfg=1.")
    active = []
    resolved_entries = []
    for entry in stack.entries:
        if not isinstance(entry, StackEntry) or not isinstance(entry.artifact, GuidanceArtifact):
            raise GuidanceError(
                "DSCI_ARTIFACT_INVALID",
                "Stack entries must contain loaded DSCI artifacts.",
            )
        entry = replace(entry, artifact=resolve_artifact(entry.artifact, identity.family))
        resolved_entries.append(entry)
        validate_artifact(entry.artifact)
        if entry.artifact.family != identity.family:
            raise GuidanceError(
                "DSCI_EMBEDDING_MODEL_MISMATCH",
                f"Slot {entry.slot or '?'} is {entry.artifact.family}, but MODEL is {identity.family}.",
                fix="Load an embedding trained for the detected model family.",
                slot=entry.slot,
            )
        for key in _PROVENANCE_KEYS + ("variant",):
            expected = entry.artifact.metadata.get(key)
            actual = identity.variant if key == "variant" else provenance.get(key)
            if expected is not None and actual is not None and str(expected) != str(actual):
                warnings.append(
                    f"Slot {entry.slot or '?'} embedding {key} ({expected}) differs from loaded model ({actual})."
                )
        if 0 < strength_value < 1 and "anchor" not in entry.artifact.tensors:
            raise GuidanceError(
                "DSCI_ARTIFACT_INVALID",
                "Token interpolation requires the artifact's saved anchor.",
                fix="Load a native export with its anchor, or use token strength 1.",
            )
        slot_strength = nonnegative(entry.strength, f"Slot {entry.slot or '?'} strength")
        if slot_strength and strength_value:
            active.append((entry, slot_strength))
    weights = [strength for _, strength in active]
    if mix_mode == "Style blend" and weights:
        maximum = max(weights)
        scaled = [weight / maximum for weight in weights]
        total = math.fsum(scaled)
        weights = [weight / total for weight in scaled]
    # Auto ties prediction gain to text CFG (g = c), applying 2x only when porting a Z Image Base bank to Turbo.
    z_turbo_target = _is_z_image_turbo_target(identity, provenance, cfg)
    try:
        if gain_mode == "Auto":
            entry_mults = [
                2.0 if (z_turbo_target and _is_z_image_base_artifact(entry.artifact)) else 1.0
                for entry, _ in active
            ]
            if active and all(mult == 2.0 for mult in entry_mults):
                gain = 2.0 * cfg
                coefficients = [gain * weight for weight in weights]
                total_gain = (
                    gain if mix_mode == "Style blend" and weights else math.fsum(coefficients)
                )
            else:
                gain = cfg
                coefficients = [
                    gain * weight * mult for weight, mult in zip(weights, entry_mults, strict=True)
                ]
                if (
                    mix_mode == "Style blend"
                    and weights
                    and all(mult == 1.0 for mult in entry_mults)
                ):
                    total_gain = gain
                else:
                    total_gain = math.fsum(coefficients)
        else:
            gain = custom
            coefficients = [gain * weight for weight in weights]
            total_gain = gain if mix_mode == "Style blend" and weights else math.fsum(coefficients)
        terms = [
            PredictionBranch("negative", 1 - cfg),
            PredictionBranch("text", cfg - total_gain),
        ]
        for i, ((entry, _), coefficient) in enumerate(zip(active, coefficients, strict=True), 1):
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
            "DSCI_CONTROLS_INVALID",
            "Combined gains overflow. Reduce the strengths or gain.",
        ) from exc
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
        tuple(resolved_entries),
        strength_value,
    )
