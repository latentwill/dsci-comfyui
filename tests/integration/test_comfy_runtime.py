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

from kef_guidance import (
    GuidanceStack,
    StackEntry,
    plan_guidance,
    resolve_model_identity,
)
from kef_guidance.runtime import make_guider


class TinyDenoiser(torch.nn.Module):
    """A cheap deterministic denoiser; native condition processing remains real."""

    def __init__(self, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.contexts = []
        self.adapter_inputs = []
        self.dtype = torch.float32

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


def sample(guider):
    noise = torch.ones(1, 16, 2, 2)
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
def test_real_sampler_zero_effect_matches_native_and_repeated_runs(family, bank, conditioning):
    model = patcher(family)
    positive = conditioning(family)
    native = samplers.CFGGuider(model)
    native.inner_set_conds({"positive": positive})
    native.set_cfg(1)
    baseline = sample(native)
    plan = plan_guidance(
        resolve_model_identity(model), GuidanceStack([StackEntry(bank(family), 0)])
    )
    guider = make_guider(model, positive, None, plan)
    assert torch.equal(sample(guider), baseline)
    assert torch.equal(sample(guider), baseline)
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
