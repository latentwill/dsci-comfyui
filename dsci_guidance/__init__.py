"""Public, ComfyUI-independent DSCI guidance contracts."""

from .artifacts import GuidanceArtifact, load_artifact, validate_artifact
from .errors import GuidanceError, RunDiagnostics
from .planning import (
    AdapterProfile,
    GuidancePlan,
    GuidanceStack,
    ModelIdentity,
    PredictionBranch,
    StackEntry,
    get_adapter,
    plan_guidance,
    resolve_model_identity,
)

__all__ = [
    "AdapterProfile",
    "GuidanceArtifact",
    "GuidanceError",
    "GuidancePlan",
    "GuidanceStack",
    "ModelIdentity",
    "PredictionBranch",
    "RunDiagnostics",
    "StackEntry",
    "get_adapter",
    "load_artifact",
    "plan_guidance",
    "resolve_model_identity",
    "validate_artifact",
]
