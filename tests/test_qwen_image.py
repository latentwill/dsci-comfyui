"""Original Qwen: native packed velocity CFG and authoritative pipeline sigmas."""

import math
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from dsci_guidance import (
    GuidanceError,
    GuidanceStack,
    StackEntry,
    plan_guidance,
    resolve_model_identity,
)
from dsci_guidance.qwen import compose_normalized, image_tokens
from dsci_guidance.scheduling import prepare_sampling_sigmas, qwen_sigmas


def pack(value):
    batch, channels = value.shape[:2]
    height, width = value.shape[-2:]
    return (
        value.reshape(batch, channels, height // 2, 2, width // 2, 2)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(batch, -1, 64)
    )


def unpack(value, shape):
    batch, channels = shape[:2]
    height, width = shape[-2:]
    return (
        value.reshape(batch, height // 2, width // 2, channels, 2, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(shape)
    )


@pytest.mark.parametrize("shape", [(2, 16, 4, 6), (2, 16, 1, 4, 6)])
@pytest.mark.parametrize(
    "mode,gain,strengths",
    [
        ("Independent", None, [1]),
        ("Independent", None, []),
        ("Independent", None, [0]),
        ("Independent", 0, [1]),
        ("Independent", 1.25, [0.4, 0.8]),
        ("Independent", 7, [2, 3]),  # Negative text coefficient is intentional.
        ("Style blend", None, [1, 3]),
        ("Style blend", 6, [1, 3]),
    ],
)
def test_native_packed_formula_and_effective_conditional(
    shape, mode, gain, strengths, bank, native_model
):
    cfg = 4.0
    plan = plan_guidance(
        resolve_model_identity(native_model("qwen-image")),
        GuidanceStack(
            [
                StackEntry(bank("qwen-image", value=i + 1), strength)
                for i, strength in enumerate(strengths)
            ]
        ),
        text_cfg=cfg,
        negative_connected=True,
        mix_mode=mode,
        gain_mode="Auto" if gain is None else "Custom",
        concept_gain=1 if gain is None else gain,
    )
    generator = torch.Generator().manual_seed(71)
    x = torch.randn(shape, dtype=torch.float64, generator=generator)
    sigma = torch.tensor([0.2, 0.8], dtype=x.dtype)
    scale = sigma.reshape(-1, *([1] * (x.ndim - 1)))
    velocities = {
        branch.key: torch.randn(shape, dtype=x.dtype, generator=generator)
        for branch in plan.branches
    }
    predictions = {key: x - scale * value for key, value in velocities.items()}
    # Independent reference uses official [B, sequence, 64] packing, not the
    # implementation's spatial reduction. "Positive" means rail, not c_i > 0.
    conditional = sum(
        pack(velocities[b.key]) * (b.coefficient / cfg)
        for b in plan.branches
        if b.key != "negative"
    )
    negative = pack(velocities["negative"])
    guided = negative + cfg * (conditional - negative)
    normalized = guided * (
        conditional.norm(dim=-1, keepdim=True) / guided.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    )
    expected = x - scale * unpack(normalized, shape)
    result = compose_normalized(plan, predictions, x, sigma)
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
    assert not torch.allclose(result, plan.compose(predictions))
    torch.testing.assert_close(pack((x - result) / scale).norm(dim=-1), conditional.norm(dim=-1))
    if len(plan.branches) == 2:
        # Full-bank Auto prunes text; no bank prunes concepts. Neither norm
        # reference requires a branch that coefficient pruning removed.
        assert set(predictions) in ({"negative", "concept_1"}, {"negative", "text"})


@pytest.mark.parametrize("sigma_value", [1.0, 0.25, 1e-5])
@pytest.mark.parametrize("guided_value", [0.0, 1e-12])
def test_native_clamp_is_in_velocity_not_denoised_space(sigma_value, guided_value, native_model):
    plan = plan_guidance(
        resolve_model_identity(native_model("qwen-image")),
        GuidanceStack(),
        text_cfg=2,
        negative_connected=True,
    )
    x = torch.zeros(1, 16, 1, 2, 2, dtype=torch.float64)
    positive = torch.full_like(x, 1e-10)
    negative = 2 * positive - guided_value
    predictions = {"text": -sigma_value * positive, "negative": -sigma_value * negative}
    result = compose_normalized(plan, predictions, x, torch.tensor(sigma_value, dtype=x.dtype))
    actual_guided = negative + 2 * (positive - negative)
    expected = (
        -sigma_value * actual_guided * (positive.norm() / actual_guided.norm().clamp(min=1e-8))
    )
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-30)
    assert torch.isfinite(result).all()


def test_zero_sigma_returns_linear_endpoint_per_batch(native_model):
    plan = plan_guidance(
        resolve_model_identity(native_model("qwen-image")),
        GuidanceStack(),
        text_cfg=4,
        negative_connected=True,
    )
    x = torch.ones(2, 16, 1, 2, 2)
    predictions = {"text": torch.full_like(x, 2), "negative": torch.full_like(x, -1)}
    result = compose_normalized(plan, predictions, x, torch.tensor([0.0, 0.5]))
    assert torch.equal(result[0], plan.compose(predictions)[0])
    assert torch.isfinite(result).all()


@pytest.mark.parametrize(
    "shape",
    [(1, 64, 4, 4), (1, 16, 2, 4, 4), (1, 16, 3, 4), (1, 16, 4, 5), (1, 16, 0, 4), (16, 4, 4)],
)
def test_original_geometry_rejects_non_image_or_wrong_packing(shape):
    with pytest.raises(GuidanceError, match="Original Qwen"):
        image_tokens(torch.empty(shape))


def test_prediction_and_sigma_shapes_are_checked(native_model):
    plan = plan_guidance(
        resolve_model_identity(native_model("qwen-image")),
        GuidanceStack(),
        text_cfg=4,
        negative_connected=True,
    )
    x = torch.ones(2, 16, 1, 4, 4)
    with pytest.raises(ValueError, match="shape"):
        compose_normalized(plan, {"negative": x, "text": x[:, :, :, :2]}, x, torch.ones(2))
    with pytest.raises(GuidanceError, match="sigma"):
        compose_normalized(plan, {"negative": x, "text": x}, x, torch.ones(3))


@pytest.mark.parametrize("steps,tokens", [(20, 1024), (50, 4096), (40, 6144)])
def test_original_official_pipeline_grid_and_scheduler_config(steps, tokens):
    # Qwen/Qwen-Image@75e0b4be04f60ec59a75f475837eced720f823b6,
    # scheduler/scheduler_config.json: .5/.9 at 256/8192, exponential, terminal .02.
    # pipeline_qwenimage explicitly passes linspace(1, 1/N, N). The sibling
    # preview's bare scheduler.set_timesteps instead ends its initial grid .001.
    mu = 0.5 + (tokens - 256) * (0.9 - 0.5) / (8192 - 256)
    shift = math.exp(mu)
    grid = torch.linspace(1, 1 / steps, steps, dtype=torch.float64)
    shifted = shift * grid / (1 + (shift - 1) * grid)
    expected = 1 - (1 - shifted) * (1 - 0.02) / (1 - shifted[-1])
    result = qwen_sigmas(steps, tokens)
    torch.testing.assert_close(result[:-1].double(), expected, rtol=1e-6, atol=2e-7)
    assert result[-1] == 0
    default_grid = torch.linspace(1, 0.001, steps, dtype=torch.float64)
    shifted_default = shift * default_grid / (1 + (shift - 1) * default_grid)
    wrong = 1 - (1 - shifted_default) * 0.98 / (1 - shifted_default[-1])
    assert not torch.allclose(result[1:-2].double(), wrong[1:-1], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shape,tokens", [((1, 16, 128, 128), 4096), ((2, 16, 1, 64, 96), 1536)])
def test_original_schedule_routes_adapted_geometry_and_preserves_custom(
    shape, tokens, native_model, monkeypatch
):
    native = torch.linspace(1, 0, 5)
    monkeypatch.setitem(
        sys.modules, "comfy.samplers", SimpleNamespace(calculate_sigmas=lambda *args: native)
    )
    model = SimpleNamespace(get_model_object=lambda key: object())
    identity = resolve_model_identity(native_model("qwen-image"))
    latent = torch.empty(shape)
    snapshot = native.clone()
    assert torch.equal(
        prepare_sampling_sigmas(model, identity, latent, native), qwen_sigmas(4, tokens)
    )
    assert torch.equal(native, snapshot)
    for custom in (native[1:], torch.tensor([1.0, 0.1, 0]), torch.tensor([1.0, 0])):
        assert prepare_sampling_sigmas(model, identity, latent, custom) is custom
    for variant in ("turbo", "distilled"):
        assert (
            prepare_sampling_sigmas(model, replace(identity, variant=variant), latent, native)
            is native
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_native_normalization_accumulates_in_fp32_and_preserves_dtype(dtype, native_model):
    plan = plan_guidance(
        resolve_model_identity(native_model("qwen-image")),
        GuidanceStack(),
        text_cfg=4,
        negative_connected=True,
    )
    x = torch.zeros(1, 16, 1, 4, 4, dtype=dtype)
    # Exactly representable x0 inputs isolate accumulation from denoiser rounding.
    text = torch.arange(x.numel(), dtype=torch.float32).reshape_as(x).remainder(7).to(dtype)
    negative = torch.flip(text, dims=(-1,)) * -0.5
    predictions = {"text": text, "negative": negative}
    result = compose_normalized(plan, predictions, x, torch.tensor([0.5]))
    vp = pack(-text.float() / 0.5)
    vn = pack(-negative.float() / 0.5)
    vg = vn + 4 * (vp - vn)
    vg *= vp.norm(dim=-1, keepdim=True) / vg.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    expected = (-0.5 * unpack(vg, x.shape)).to(dtype)
    assert result.dtype == dtype
    torch.testing.assert_close(result, expected)
