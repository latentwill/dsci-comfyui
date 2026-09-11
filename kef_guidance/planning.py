"""Model routing and deterministic prediction-space guidance planning."""
from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class AdapterProfile:
    family: str
    requires_variant: bool = False
    supports_negative: bool = True
    runtime_qualified: bool = False


_PROFILES = {
    "qwen-image": AdapterProfile("qwen-image", requires_variant=True),
    "krea2": AdapterProfile("krea2", requires_variant=True),
    "flux2-klein-9b": AdapterProfile("flux2-klein-9b", requires_variant=True),
    "z-image": AdapterProfile("z-image", requires_variant=True),
    "anima": AdapterProfile("anima", requires_variant=True),
}


def _unwrap(model: Any) -> Any:
    seen = set()
    while hasattr(model, "model") and id(model) not in seen:
        seen.add(id(model)); model = model.model
    return model


def resolve_model_identity(model: Any) -> ModelIdentity:
    """Resolve only explicit loader/config identity; never use class substrings."""
    raw = _unwrap(model)
    config = getattr(raw, "config", None) or getattr(raw, "model_config", None) or {}
    if not isinstance(config, dict):
        config = getattr(config, "__dict__", {})
    family = config.get("kef_family") or config.get("family")
    variant = config.get("kef_variant") or config.get("variant")
    if family not in _PROFILES:
        raise GuidanceError("KEF_MODEL_UNSUPPORTED", "MODEL has no registered KEF family identity.", fix="Use a supported loader that supplies validated KEF model metadata.", actual=family or type(raw).__name__)
    profile = _PROFILES[family]
    if profile.requires_variant and not variant:
        raise GuidanceError("KEF_MODEL_AMBIGUOUS", f"{family} needs trusted Base/Turbo/distilled provenance.", fix="Use a loader that supplies validated checkpoint metadata.", family=family)
    return ModelIdentity(family, str(variant) if variant else None, type(raw).__name__, str(config.get("architecture_signature", family)), "verified-loader-metadata", ("config.kef_family", "config.kef_variant"))


def get_adapter(identity_or_family: ModelIdentity | str) -> AdapterProfile:
    family = identity_or_family.family if isinstance(identity_or_family, ModelIdentity) else identity_or_family
    try: return _PROFILES[family]
    except KeyError as exc: raise GuidanceError("KEF_MODEL_UNSUPPORTED", "No KEF adapter is registered for this model.", fix="Use a supported checkpoint or install an adapter version that supports it.", actual=family) from exc


@dataclass(frozen=True)
class StackEntry:
    artifact: GuidanceArtifact
    strength: float = 1.0
    slot: int | None = None


@dataclass(frozen=True)
class GuidanceStack:
    entries: tuple[StackEntry, ...]
    def __init__(self, entries=()): object.__setattr__(self, "entries", tuple(entries))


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
    def compose(self, predictions: dict[str, Any]):
        output = None
        for branch in self.branches:
            if branch.key not in predictions: raise KeyError(f"Missing prediction branch: {branch.key}")
            term = predictions[branch.key] * branch.coefficient
            output = term if output is None else output + term
        return output
    def report(self):
        return {"model": {"family": self.identity.family, "variant": self.identity.variant, "verification_status": self.identity.verification_status}, "text_cfg": self.text_cfg, "gain": self.gain, "weights": list(self.weights), "mix_mode": self.mix_mode, "negative_active": self.negative_active, "prediction_branch_count": len(self.branches), "branches": [{"key": b.key, "coefficient": b.coefficient, "artifact": b.artifact.source_name if b.artifact else None} for b in self.branches]}
    to_dict = report


def plan_guidance(identity: ModelIdentity, stack: GuidanceStack, *, text_cfg=1.0, mix_mode="Independent", gain_mode="Auto", concept_gain=1.0, negative_connected=False, require_runtime=False) -> GuidancePlan:
    profile = get_adapter(identity)
    if require_runtime and not profile.runtime_qualified:
        raise GuidanceError("KEF_RUNTIME_UNAVAILABLE", f"{identity.family} is registered but its native ComfyUI endpoint is not qualified in this release.", fix="Use KEF Model & Embedding Info or install a release with a qualified adapter.", family=identity.family)
    if mix_mode not in {"Independent", "Style blend"} or gain_mode not in {"Auto", "Custom"}: raise GuidanceError("KEF_ARTIFACT_INVALID", "Unknown guidance control value.", fix="Use a listed node control value.")
    cfg, custom = float(text_cfg), float(concept_gain)
    if cfg < 0 or custom < 0: raise GuidanceError("KEF_ARTIFACT_INVALID", "CFG and gain must be nonnegative.", fix="Use nonnegative control values.")
    if not profile.supports_negative and (negative_connected or cfg != 1): raise GuidanceError("KEF_NEGATIVE_UNSUPPORTED", "This distilled profile requires CFG 1 with no negative conditioning.", fix="Disconnect negative and use CFG 1.")
    if profile.supports_negative and cfg != 1 and not negative_connected: raise GuidanceError("KEF_NEGATIVE_REQUIRED", "CFG differs from 1 but negative conditioning is not connected.", fix="Connect a normal or empty negative encoding.")
    entries = stack.entries
    for entry in entries:
        validate_artifact(entry.artifact)
        if entry.artifact.family != identity.family: raise GuidanceError("KEF_EMBEDDING_MODEL_MISMATCH", f"Slot {entry.slot or '?'} is {entry.artifact.family}, but MODEL is {identity.family}.", fix="Load an embedding trained for the detected MODEL family.", slot=entry.slot, family=identity.family)
        if entry.strength < 0: raise GuidanceError("KEF_ARTIFACT_INVALID", "Embedding strength must be nonnegative.", fix="Use a nonnegative strength.", slot=entry.slot)
    active = [e for e in entries if e.strength > 0]
    weights = [e.strength for e in active]
    if mix_mode == "Style blend" and sum(weights): weights = [w / sum(weights) for w in weights]
    gain = cfg if gain_mode == "Auto" else custom
    terms = [("negative", 1 - cfg, None), ("text", cfg - gain * sum(weights), None)] + [(f"concept_{i+1}", gain * w, e.artifact) for i, (e, w) in enumerate(zip(active, weights))]
    epsilon = 1e-12
    return GuidancePlan(identity, cfg, gain, tuple(weights), tuple(PredictionBranch(k, c, a) for k, c, a in terms if abs(c) > epsilon), bool(negative_connected and cfg != 1), mix_mode)
