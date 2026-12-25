"""Opt-in CPU integration against a real ComfyUI checkout, with tiny denoisers.

COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/integration -q
These exercise the actual sampler and conditioning lifecycle, not image quality.
"""

import os
import sys
from pathlib import Path

import pytest
import torch

COMFYUI_PATH = os.environ.get("COMFYUI_PATH")
if not COMFYUI_PATH:
    pytest.skip(
        "Set COMFYUI_PATH to run the real ComfyUI CPU integration suite",
        allow_module_level=True,
    )
sys.path.append(str(Path(COMFYUI_PATH).resolve()))
from comfy.cli_args import args

args.cpu = True
from comfy import model_base, model_patcher, samplers, supported_models
from comfy.ldm.anima.model import Anima as NativeAnima

from dsci_guidance import (
    GuidanceStack,
    StackEntry,
    plan_guidance,
    resolve_model_identity,
)
from dsci_guidance.runtime import make_guider


class TinyDenoiser(torch.nn.Module):
    """A cheap deterministic denoiser; native condition processing remains real."""

    def __init__(self, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.contexts = []
        self.adapter_inputs = []
        self.dtype = torch.float32

    def reset_prefix_cache(self, enabled=False):
        # QwenImage21 native lifecycle calls this even without reference prefixes.
        pass

    def forward(self, x, timestep, context, **kwargs):
        self.contexts.append(context.detach().clone())
        return torch.ones_like(x) * context.mean(dim=(1, 2)).reshape(-1, *([1] * (x.ndim - 1)))

    def llm_adapter(self, text, ids):
        self.adapter_inputs.append(text.detach().clone())
        return text[:, : ids.shape[1]] + 3

    # Real Anima preprocessing, including weighting and 512-token padding.
    preprocess_text_embeds = NativeAnima.preprocess_text_embeds


def patcher(family):
    config_class, base_class, unet, model_type = {
        "qwen-image": (
            supported_models.QwenImage,
            model_base.QwenImage,
            {"image_model": "qwen_image"},
            model_base.ModelType.FLUX,
        ),
        "qwen-image-2.1": (
            supported_models.QwenImage21 if hasattr(supported_models, "QwenImage21") else None,
            model_base.QwenImage21 if hasattr(model_base, "QwenImage21") else None,
            {"image_model": "qwen_image21"},
            model_base.ModelType.FLUX,
        ),
        "krea2": (
            supported_models.Krea2,
            model_base.Krea2,
            {"image_model": "krea2", "txtlayers": 12, "txtdim": 2560},
            model_base.ModelType.FLUX,
        ),
        "flux2-klein-9b": (
            supported_models.Flux2,
            model_base.Flux2,
            {
                "image_model": "flux2",
                "context_in_dim": 12288,
                "hidden_size": 4096,
                "in_channels": 128,
                "out_channels": 128,
            },
            model_base.ModelType.FLUX,
        ),
        "z-image": (
            supported_models.ZImage,
            model_base.Lumina2,
            {"image_model": "lumina2", "dim": 3840, "cap_feat_dim": 2560},
            model_base.ModelType.FLOW,
        ),
        "anima": (
            supported_models.Anima,
            model_base.Anima,
            {"image_model": "anima"},
            model_base.ModelType.FLOW,
        ),
    }[family]
    if config_class is None:
        pytest.skip("This ComfyUI checkout predates Qwen Image 2.1 support")
    config = config_class({**unet, "dtype": torch.float32})
    model = base_class.__new__(base_class)
    model_base.BaseModel.__init__(
        model,
        config,
        model_type=model_type,
        device=torch.device("cpu"),
        unet_model=TinyDenoiser,
    )
    return model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))


class OriginalQwenReferenceGuider(samplers.CFGGuider):
    """Independent official packed-velocity formula, with real Comfy conditioning."""

    def predict_noise(self, x, timestep, model_options=None, seed=None):
        options = self.model_options if model_options is None else model_options
        if self.cfg <= 1:
            return super().predict_noise(x, timestep, options, seed)
        positive, negative = samplers.calc_cond_batch(
            self.inner_model,
            [self.conds["positive"], self.conds["negative"]],
            x,
            timestep,
            options,
        )
        sigma = timestep.reshape(-1, *([1] * (x.ndim - 1)))
        batch, channels = x.shape[:2]
        height, width = x.shape[-2:]

        def pack(value):
            return (
                value.reshape(batch, channels, height // 2, 2, width // 2, 2)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(batch, -1, 64)
            )

        v_positive = pack((x - positive) / sigma)
        v_negative = pack((x - negative) / sigma)
        velocity = v_negative + self.cfg * (v_positive - v_negative)
        velocity = velocity * (
            v_positive.norm(dim=-1, keepdim=True)
            / velocity.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        )
        velocity = (
            velocity.reshape(batch, height // 2, width // 2, channels, 2, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape_as(x)
        )
        return x - sigma * velocity


def sample(guider):
    channels = guider.model_patcher.model.latent_format.latent_channels
    noise = torch.ones(1, channels, 2, 2)
    latent = torch.zeros_like(noise)
    with torch.inference_mode():
        return guider.sample(
            noise,
            latent,
            samplers.sampler_object("euler"),
            torch.tensor([1.0, 0.5, 0.0]),
            seed=42,
            disable_pbar=True,
        )


@pytest.mark.parametrize(
    "family", ["qwen-image", "qwen-image-2.1", "krea2", "flux2-klein-9b", "z-image", "anima"]
)
@pytest.mark.parametrize("cfg", [1.0, 1.5, 3.5, 4.0])
def test_real_sampler_zero_effect_matches_native_and_repeated_runs(family, cfg, bank, conditioning):
    model = patcher(family)
    positive = conditioning(family)
    native = (
        OriginalQwenReferenceGuider(model) if family == "qwen-image" else samplers.CFGGuider(model)
    )
    negative = conditioning(family) if cfg != 1 else None
    if negative is not None:
        negative = [[tensor * 0.37, dict(metadata)] for tensor, metadata in negative]
    native_conditions = {"positive": positive}
    if negative is not None:
        native_conditions["negative"] = negative
    native.inner_set_conds(native_conditions)
    native.set_cfg(cfg)
    baseline = sample(native)
    plan = plan_guidance(
        resolve_model_identity(model),
        GuidanceStack([StackEntry(bank(family), 0)]),
        text_cfg=cfg,
        negative_connected=negative is not None,
    )
    guider = make_guider(model, positive, negative, plan)
    for _ in range(2):
        result = sample(guider)
        if family == "qwen-image":
            torch.testing.assert_close(result, baseline, rtol=1e-6, atol=1e-6)
        else:
            assert torch.equal(result, baseline)
    assert "sampler_cfg_function" not in model.model_options
    assert not hasattr(guider, "conds")


@pytest.mark.parametrize(
    "family", ["qwen-image", "qwen-image-2.1", "krea2", "flux2-klein-9b", "z-image", "anima"]
)
def test_real_sampler_multiple_concepts_and_native_boundaries(family, bank, conditioning):
    model = patcher(family)
    positive = conditioning(family)
    plan = plan_guidance(
        resolve_model_identity(model),
        GuidanceStack(
            [
                StackEntry(bank(family, count=2, value=10), 0.5),
                StackEntry(bank(family, count=4, value=20), 0.75),
            ]
        ),
    )
    guider = make_guider(model, positive, None, plan)
    result = sample(guider)
    assert torch.isfinite(result).all()
    contexts = model.model.diffusion_model.contexts
    length = 512 if family in ("anima", "flux2-klein-9b") else 3
    assert {context.shape[1] for context in contexts} == {
        length,
        length + 2,
        length + 4,
    }
    for context in contexts:
        if context.shape[1] == length + 2:
            assert torch.all(context[:, -2:] == 10)
        elif context.shape[1] == length + 4:
            assert torch.all(context[:, -4:] == 20)
    if family == "anima":
        # Text + two concepts each adapt original raw text once per sampling run.
        assert len(model.model.diffusion_model.adapter_inputs) == 3
        assert all(tensor.shape[1] == 3 for tensor in model.model.diffusion_model.adapter_inputs)
        for context in contexts:
            assert not torch.count_nonzero(context[:, 3:512])
    assert positive[0][0].shape[1] == 3


def test_real_sampler_exception_does_not_leave_hooks_or_dirty_inputs(bank, conditioning):
    model = patcher("anima")
    positive = conditioning("anima")
    plan = plan_guidance(resolve_model_identity(model), GuidanceStack([StackEntry(bank("anima"))]))
    guider = make_guider(model, positive, None, plan)
    original = model.model.diffusion_model.forward

    def fail(*args, **kwargs):
        raise RuntimeError("simulated denoiser failure")

    model.model.diffusion_model.forward = fail
    with pytest.raises(RuntimeError, match="simulated"):
        sample(guider)
    assert not hasattr(guider, "conds")
    assert not hasattr(guider, "inner_model")
    assert not hasattr(guider, "loaded_models")
    model.model.diffusion_model.forward = original
    assert torch.isfinite(sample(guider)).all()
    assert positive[0][0].shape[1] == 3
    assert not model.model.diffusion_model._forward_hooks


@pytest.mark.parametrize("strength", [0.0, 0.5, 1.0])
def test_qwen21_token_strength_matches_native_conditioned_sampling(strength, bank, conditioning):
    from dataclasses import replace

    from nodes import KEFEmbeddingGuidance

    model = patcher("qwen-image-2.1")
    source = bank("qwen-image-2.1", value=10)
    anchor = torch.full_like(source.tokens, -2)
    artifact = replace(
        source,
        metadata={**source.metadata, "anchor_semantics": "reference"},
        tensors={"tokens": source.tokens, "anchor": anchor},
    )
    positive = conditioning("qwen-image-2.1")
    # Even identical positive/negative inputs must remain separate branches.
    negative = positive
    expected_positive = positive
    if strength:
        tokens = anchor + strength * (artifact.tokens - anchor)
        expected_positive = [[torch.cat((positive[0][0], tokens.unsqueeze(0)), dim=1), {}]]
    native = samplers.CFGGuider(model)
    native.inner_set_conds({"positive": expected_positive, "negative": negative})
    native.set_cfg(1.5)
    baseline = sample(native)
    guider, _ = KEFEmbeddingGuidance().execute(
        model,
        positive,
        artifact,
        text_cfg=1.5,
        negative=negative,
        qwen21_token_strength=strength,
    )
    torch.testing.assert_close(sample(guider), baseline, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(sample(guider), baseline, rtol=1e-6, atol=1e-6)
    assert positive[0][0].shape[1] == 3
    assert not hasattr(guider, "conds")


@pytest.mark.parametrize("strength", [0.0, 1.0])
def test_shared_guider_corrects_qwen_simple_for_banked_and_native_runs(
    strength, bank, conditioning
):
    from kef_guidance.conditioning import append_conditioning
    from kef_guidance.scheduling import qwen_sigmas
    from nodes import KEFEmbeddingGuidance

    model = patcher("qwen-image-2.1")
    denoiser = model.model.diffusion_model
    original_forward = denoiser.forward

    def time_dependent(x, timestep, context, **kwargs):
        velocity = original_forward(x, timestep, context, **kwargs)
        return velocity * (1 + timestep.reshape(-1, 1, 1, 1)) + 0.1 * x

    denoiser.forward = time_dependent
    positive = conditioning("qwen-image-2.1")
    artifact = bank("qwen-image-2.1")
    native = samplers.CFGGuider(model)
    native.inner_set_conds(
        {
            "positive": append_conditioning(positive, artifact) if strength else positive,
        }
    )
    native.set_cfg(1)
    guider, _ = KEFEmbeddingGuidance().execute(
        model,
        positive,
        artifact,
        qwen21_token_strength=strength,
    )
    latent = torch.zeros(1, 64, 2, 3)
    noise = torch.randn_like(latent)
    supplied = samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 4)
    snapshot = supplied.clone()
    reference_sigmas = qwen_sigmas(4, 6)
    with torch.inference_mode():
        expected = native.sample(
            noise,
            latent,
            samplers.sampler_object("euler"),
            reference_sigmas,
            seed=42,
            disable_pbar=True,
        )
        result = guider.sample(
            noise,
            latent,
            samplers.sampler_object("euler"),
            supplied,
            seed=42,
            disable_pbar=True,
        )
        uncorrected = native.sample(
            noise,
            latent,
            samplers.sampler_object("euler"),
            supplied,
            seed=42,
            disable_pbar=True,
        )
    assert torch.equal(result, expected)
    assert not torch.equal(result, uncorrected)
    assert torch.equal(supplied, snapshot)


def test_schedule_routing_preserves_other_models_turbo_and_custom_inputs():
    from dataclasses import replace

    from kef_guidance.scheduling import prepare_sampling_sigmas, qwen_sigmas

    model = patcher("qwen-image-2.1")
    identity = resolve_model_identity(model)
    latent = torch.zeros(1, 64, 64, 64)
    simple = samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 40)
    corrected = prepare_sampling_sigmas(model, identity, latent, simple)
    assert torch.equal(corrected, qwen_sigmas(40, 4096))
    for family in ("krea2", "flux2-klein-9b", "z-image", "anima"):
        assert (
            prepare_sampling_sigmas(model, replace(identity, family=family), latent, simple)
            is simple
        )
    assert (
        prepare_sampling_sigmas(model, replace(identity, variant="turbo"), latent, simple) is simple
    )
    for custom in (simple[10:], corrected, torch.tensor([1.0, 0.5, 0.0]), torch.tensor([1.0, 0.0])):
        assert prepare_sampling_sigmas(model, identity, latent, custom) is custom


@pytest.mark.parametrize("strength", [0.0, 1.0])
@pytest.mark.parametrize("cfg", [1.0, 4.0])
def test_original_qwen_real_cpu_native_cfg_and_official_schedule(strength, cfg, bank, conditioning):
    import math

    from kef_guidance.conditioning import append_conditioning

    model = patcher("qwen-image")
    denoiser = model.model.diffusion_model

    def forward(x, timestep, context, **kwargs):
        denoiser.contexts.append(context.detach().clone())
        spatial = (
            torch.arange(x[0].numel(), dtype=x.dtype, device=x.device).reshape(1, *x.shape[1:])
            / x[0].numel()
        )
        text = context.mean(dim=(1, 2)).reshape(-1, *([1] * (x.ndim - 1)))
        time = timestep.reshape(-1, *([1] * (x.ndim - 1)))
        return torch.sin(spatial * 7 + text) * (1 + time) + 0.1 * x

    denoiser.forward = forward
    positive = conditioning("qwen-image")
    positive[0][0].fill_(0.75)
    negative = conditioning("qwen-image")
    negative[0][0].fill_(-0.25)
    artifact = bank("qwen-image", value=2)
    reference = OriginalQwenReferenceGuider(model)
    reference.inner_set_conds(
        {
            "positive": append_conditioning(positive, artifact) if strength else positive,
            "negative": negative,
        }
    )
    reference.set_cfg(cfg)
    plan = plan_guidance(
        resolve_model_identity(model),
        GuidanceStack([StackEntry(artifact, strength)]),
        text_cfg=cfg,
        negative_connected=True,
    )
    guider = make_guider(model, positive, negative, plan)
    # SamplerCustomAdvanced supplies Qwen's adapted singleton temporal axis.
    latent = torch.zeros(1, 16, 1, 4, 6)
    noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(42))
    supplied = samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 5)
    # Independent original pipeline schedule: six packed image tokens, not 24.
    mu = 0.5 + (6 - 256) * 0.4 / (8192 - 256)
    grid = torch.linspace(1, 1 / 5, 5, dtype=torch.float64)
    shifted = math.exp(mu) * grid / (1 + (math.exp(mu) - 1) * grid)
    expected_sigmas = torch.cat(
        ((1 - (1 - shifted) * 0.98 / (1 - shifted[-1])).float(), torch.zeros(1))
    )
    with torch.inference_mode():
        expected = reference.sample(
            noise,
            latent,
            samplers.sampler_object("euler"),
            expected_sigmas,
            seed=42,
            disable_pbar=True,
        )
        result = guider.sample(
            noise,
            latent,
            samplers.sampler_object("euler"),
            supplied,
            seed=42,
            disable_pbar=True,
        )
    torch.testing.assert_close(result, expected, rtol=3e-6, atol=3e-6)
    assert torch.isfinite(result).all()
    lengths = {5} if strength and cfg == 1 else ({3, 5} if strength else {3})
    assert {context.shape[1] for context in denoiser.contexts} == lengths
    assert "sampler_cfg_function" not in model.model_options
    assert not hasattr(guider, "conds")
