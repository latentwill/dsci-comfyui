from types import SimpleNamespace

import pytest
import torch

from kef_guidance import (
    GuidanceError,
    GuidanceStack,
    StackEntry,
    plan_guidance,
    resolve_model_identity,
)
from kef_guidance.artifacts import FAMILY_CONTRACTS


def test_independent_plan_composes_shared_equation(bank, native_model):
    plan = plan_guidance(
        resolve_model_identity(native_model()),
        GuidanceStack([StackEntry(bank(), 2, 1)]),
        text_cfg=3,
        gain_mode="Custom",
        concept_gain=4,
        negative_connected=True,
    )
    assert {branch.key: branch.coefficient for branch in plan.branches} == {
        "negative": -2.0,
        "text": -5.0,
        "concept_1": 8.0,
    }
    assert (
        plan.compose(
            {
                "negative": torch.tensor(1.0),
                "text": torch.tensor(2.0),
                "concept_1": torch.tensor(5.0),
            }
        ).item()
        == 28
    )


def test_style_blend_normalizes(bank, native_model):
    plan = plan_guidance(
        resolve_model_identity(native_model()),
        GuidanceStack([StackEntry(bank(), 1), StackEntry(bank(value=2), 3)]),
        mix_mode="Style blend",
    )
    assert plan.weights == (0.25, 0.75)
    assert len(plan.branches) == 2


@pytest.mark.parametrize("family", FAMILY_CONTRACTS)
@pytest.mark.parametrize("artifact_family", FAMILY_CONTRACTS)
def test_all_family_pairs_including_disabled_slots(family, artifact_family, bank, native_model):
    stack = GuidanceStack([StackEntry(bank(artifact_family), 0, 2)])
    identity = resolve_model_identity(native_model(family))
    if family == artifact_family:
        assert plan_guidance(identity, stack).branches[0].key == "text"
    else:
        with pytest.raises(GuidanceError, match="DSCI_EMBEDDING_MODEL_MISMATCH"):
            plan_guidance(identity, stack)


@pytest.mark.parametrize("field", ["text_cfg", "concept_gain", "strength"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, True, "garbage", None])
def test_invalid_numeric_controls(field, value, bank, native_model):
    kwargs = {field: value} if field != "strength" else {}
    entry = StackEntry(bank(), value if field == "strength" else 1)
    with pytest.raises(GuidanceError, match="DSCI_CONTROLS_INVALID"):
        plan_guidance(resolve_model_identity(native_model()), GuidanceStack([entry]), **kwargs)


def test_huge_relative_weights_normalize_without_overflow(bank, native_model):
    plan = plan_guidance(
        resolve_model_identity(native_model()),
        GuidanceStack([StackEntry(bank(), 1e308), StackEntry(bank(value=2), 1e308)]),
        mix_mode="Style blend",
    )
    assert plan.weights == (0.5, 0.5)
    with pytest.raises(GuidanceError, match="overflow"):
        plan_guidance(
            plan.identity,
            GuidanceStack([StackEntry(bank(), 1e308)]),
            gain_mode="Custom",
            concept_gain=10,
        )


def test_tiny_strength_survives_and_duplicates_share_a_prediction(bank, native_model):
    artifact = bank()
    identity = resolve_model_identity(native_model())
    plan = plan_guidance(identity, GuidanceStack([StackEntry(artifact, 1e-14)]))
    assert plan.branches[-1].coefficient == 1e-14
    plan = plan_guidance(
        identity,
        GuidanceStack([StackEntry(artifact, 0.25), StackEntry(artifact, 0.75)]),
    )
    assert len(plan.branches) == 1
    prediction = torch.randn(2, 3, dtype=torch.bfloat16)
    assert plan.compose({plan.branches[0].key: prediction}) is prediction


@pytest.mark.parametrize("zero", ["gain", "strength", "empty"])
def test_zero_effect_is_text_only(zero, bank, native_model):
    stack = GuidanceStack(
        [] if zero == "empty" else [StackEntry(bank(), 0 if zero == "strength" else 1)]
    )
    plan = plan_guidance(
        resolve_model_identity(native_model()),
        stack,
        gain_mode="Custom",
        concept_gain=0 if zero == "gain" else 1,
    )
    assert [(b.key, b.coefficient) for b in plan.branches] == [("text", 1)]


def test_missing_negative_and_declared_distilled_policy(native_model):
    with pytest.raises(GuidanceError, match="DSCI_NEGATIVE_REQUIRED"):
        plan_guidance(resolve_model_identity(native_model()), GuidanceStack(), text_cfg=2)
    with pytest.raises(GuidanceError, match="DSCI_NEGATIVE_UNSUPPORTED"):
        plan_guidance(
            resolve_model_identity(native_model(kef_variant="turbo")),
            GuidanceStack(),
            negative_connected=True,
        )


def test_provenance_mismatch_is_not_ignored(bank, native_model):
    identity = resolve_model_identity(native_model(model_revision="b" * 40))
    plan = plan_guidance(identity, GuidanceStack([StackEntry(bank(model_revision="a" * 40), 0)]))
    assert any("model_revision" in warning and "differs" in warning for warning in plan.warnings)


def test_model_identity_never_guesses_from_name_or_width(native_model):
    with pytest.raises(GuidanceError, match="DSCI_MODEL_UNSUPPORTED"):
        resolve_model_identity(type("QwenImage", (), {})())
    for config in (
        dict(image_model="flux2", context_in_dim=7680),
        dict(image_model="lumina2", dim=2304, cap_feat_dim=2560),
        dict(image_model="krea2", txtlayers=1, txtdim=2560),
        dict(image_model="zimage_pixel", dim=3840, cap_feat_dim=2560),
    ):
        with pytest.raises(GuidanceError, match="DSCI_MODEL_UNSUPPORTED"):
            resolve_model_identity(
                SimpleNamespace(model_config=SimpleNamespace(unet_config=config))
            )
    assert resolve_model_identity(native_model("qwen-image-2.1")).family == "qwen-image-2.1"
    model = native_model()
    model.model.model_config.kef_family = "qwen-image"
    with pytest.raises(GuidanceError, match="conflicts"):
        resolve_model_identity(model)


def test_wrappers_and_inherited_configs_are_detected(native_model):
    model = native_model("anima")
    assert (
        resolve_model_identity(SimpleNamespace(model=SimpleNamespace(model=model))).family
        == "anima"
    )
    cyc = SimpleNamespace()
    cyc.model = cyc
    with pytest.raises(GuidanceError, match="cyclic"):
        resolve_model_identity(cyc)


def test_fp32_delta_composition_preserves_small_differences(bank, native_model):
    plan = plan_guidance(
        resolve_model_identity(native_model()), GuidanceStack([StackEntry(bank(), 2)])
    )
    text = torch.tensor([1000, 1004], dtype=torch.bfloat16)
    concept = torch.tensor([1004, 1008], dtype=torch.bfloat16)
    result = plan.compose({"text": text, "concept_1": concept})
    assert torch.equal(result, (text.float() + 2 * (concept.float() - text.float())).to(text.dtype))


def test_invalid_stack_entries_are_actionable(native_model):
    with pytest.raises(GuidanceError, match="DSCI_ARTIFACT_INVALID"):
        plan_guidance(resolve_model_identity(native_model()), GuidanceStack([object()]))
