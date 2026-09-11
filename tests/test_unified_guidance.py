import pytest
import torch

from kef_guidance import GuidanceArtifact, GuidanceError, GuidanceStack, StackEntry, plan_guidance, resolve_model_identity


def artifact(family="z-image", width=2560):
    spaces = {
        "z-image": "post-qwen3-penultimate-pre-cap-embedder",
        "qwen-image": "pre-text-normalization",
    }
    return GuidanceArtifact(torch.ones(2, width), {
        "schema_version": 1, "family": family, "method": "append", "method_version": 1,
        "injection_space": spaces[family], "num_tokens": 2, "anchor_semantics": "none",
    }, "a" * 64, "concept.safetensors")


class Model:
    config = {"kef_family": "z-image", "kef_variant": "turbo"}


def test_independent_plan_composes_shared_equation():
    plan = plan_guidance(resolve_model_identity(Model()), GuidanceStack([StackEntry(artifact(), 2, 1)]), text_cfg=3, gain_mode="Custom", concept_gain=4, negative_connected=True)
    assert {branch.key: branch.coefficient for branch in plan.branches} == {"negative": -2.0, "text": -5.0, "concept_1": 8.0}
    assert plan.compose({"negative": torch.tensor(1.), "text": torch.tensor(2.), "concept_1": torch.tensor(5.)}).item() == 28


def test_style_blend_normalizes_and_zero_entries_are_validated():
    plan = plan_guidance(resolve_model_identity(Model()), GuidanceStack([StackEntry(artifact(), 1, 1), StackEntry(artifact(), 3, 2)]), mix_mode="Style blend", text_cfg=1)
    assert plan.weights == (0.25, 0.75)
    assert plan.report()["prediction_branch_count"] == 2


def test_cross_family_and_missing_negative_are_actionable():
    with pytest.raises(GuidanceError, match="KEF_EMBEDDING_MODEL_MISMATCH"):
        plan_guidance(resolve_model_identity(Model()), GuidanceStack([StackEntry(artifact("qwen-image", 3584))]))
    with pytest.raises(GuidanceError, match="KEF_NEGATIVE_REQUIRED"):
        plan_guidance(resolve_model_identity(Model()), GuidanceStack([]), text_cfg=2)


def test_model_identity_never_guesses_from_class_name():
    with pytest.raises(GuidanceError, match="KEF_MODEL_UNSUPPORTED"):
        resolve_model_identity(object())
