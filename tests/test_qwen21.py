"""Qwen 2.1 reference schedule and token-space strength, not prediction gain."""

from dataclasses import replace

import pytest
import torch

from kef_guidance import (
    GuidanceError,
    GuidanceStack,
    StackEntry,
    plan_guidance,
    resolve_model_identity,
)
from kef_guidance.conditioning import append_conditioning


def anchored_bank(bank):
    artifact = bank("qwen-image-2.1", value=2)
    anchor = torch.full_like(artifact.tokens, -1)
    return replace(
        artifact,
        metadata={**artifact.metadata, "anchor_semantics": "reference"},
        tensors={"tokens": artifact.tokens, "anchor": anchor},
    )


def test_reference_schedule_matches_saved_diffusers_tensor():
    from kef_guidance.scheduling import qwen_sigmas

    # 2026-09-24 scheduler-reference.json: full 512px/20-step Diffusers capture.
    expected = torch.tensor(
        [
            1.0,
            0.9681665897369385,
            0.9349496960639954,
            0.9002571702003479,
            0.8639882802963257,
            0.826033353805542,
            0.7862718105316162,
            0.7445716261863708,
            0.7007874250411987,
            0.6547590494155884,
            0.606309175491333,
            0.5552418828010559,
            0.5013390779495239,
            0.444357693195343,
            0.3840264678001404,
            0.32004088163375854,
            0.25205862522125244,
            0.17969316244125366,
            0.10250639915466309,
            0.019999980926513672,
            0.0,
        ]
    )
    assert torch.equal(qwen_sigmas(20, 1024), expected)
    large = qwen_sigmas(40, 4096)
    assert large[1].item() == 0.9869637489318848
    assert large[-2].item() == expected[-2].item()
    assert torch.all(large[:-1] > large[1:])
    assert not torch.equal(qwen_sigmas(20, 4096), expected)


@pytest.mark.parametrize("steps,tokens", [(1, 4096), (0, 4096), (2.5, 4096), (40, 0)])
def test_reference_schedule_rejects_undefined_inputs(steps, tokens):
    from kef_guidance.scheduling import qwen_sigmas

    with pytest.raises(GuidanceError):
        qwen_sigmas(steps, tokens)


def test_token_strength_interpolates_before_cast_without_mutation(bank, conditioning):
    artifact = anchored_bank(bank)
    positive = conditioning("qwen-image-2.1", batch=2, mask=[[1, 1, 0], [1, 0, 0]])
    tensor, metadata = append_conditioning(positive, artifact, token_strength=0.5)[0]
    assert torch.equal(tensor[:, :3], positive[0][0])
    assert torch.equal(tensor[:, 3:], torch.full((2, 2, 4096), 0.5))
    assert torch.equal(metadata["attention_mask"], torch.tensor([[1, 1, 0, 1, 1], [1, 0, 0, 1, 1]]))
    assert torch.all(artifact.tokens == 2)
    assert torch.all(artifact.tensors["anchor"] == -1)
    assert append_conditioning(positive, artifact, token_strength=0) is positive


def test_token_strength_is_separate_from_gain_and_zero_removes_branches(bank, native_model):
    identity = resolve_model_identity(native_model("qwen-image-2.1"))
    stack = GuidanceStack([StackEntry(anchored_bank(bank))])
    half = plan_guidance(
        identity, stack, text_cfg=1.5, negative_connected=True, qwen21_token_strength=0.5
    )
    assert [(b.key, b.coefficient) for b in half.branches] == [
        ("negative", -0.5),
        ("concept_1", 1.5),
    ]
    zero = plan_guidance(
        identity, stack, text_cfg=1.5, negative_connected=True, qwen21_token_strength=0
    )
    assert [(b.key, b.coefficient) for b in zero.branches] == [("negative", -0.5), ("text", 1.5)]
    assert all(b.artifact is None for b in zero.branches)


@pytest.mark.parametrize("strength", [-0.1, 1.1, float("nan")])
def test_token_strength_rejects_invalid_range(strength, bank, native_model):
    with pytest.raises(GuidanceError):
        plan_guidance(
            resolve_model_identity(native_model("qwen-image-2.1")),
            GuidanceStack([StackEntry(anchored_bank(bank))]),
            token_strength=strength,
        )


def test_interpolation_requires_saved_anchor(bank, native_model):
    with pytest.raises(GuidanceError, match="anchor"):
        plan_guidance(
            resolve_model_identity(native_model("qwen-image-2.1")),
            GuidanceStack([StackEntry(bank("qwen-image-2.1"))]),
            qwen21_token_strength=0.5,
        )
    with pytest.raises(GuidanceError, match="anchor"):
        plan_guidance(
            resolve_model_identity(native_model()),
            GuidanceStack([StackEntry(bank())]),
            qwen21_token_strength=0.5,
        )
