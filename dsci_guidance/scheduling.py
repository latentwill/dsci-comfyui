"""Internal sampling corrections selected by the shared guider's model adapter."""

import math

import numpy as np
import torch

from .errors import GuidanceError
from .qwen import image_tokens as original_qwen_image_tokens


def qwen_sigmas(steps: int, image_tokens: int):
    if (
        isinstance(steps, bool)
        or not isinstance(steps, int)
        or steps < 2
        or isinstance(image_tokens, bool)
        or not isinstance(image_tokens, int)
        or image_tokens < 1
    ):
        raise GuidanceError(
            "DSCI_CONTROLS_INVALID",
            "Qwen Base needs at least two integer steps and a positive image token count.",
        )
    slope = (0.9 - 0.5) / (8192 - 256)
    mu = image_tokens * slope + (0.5 - slope * 256)
    sigmas = np.linspace(1.0, 1.0 / steps, steps).astype(np.float32)
    shift = math.exp(mu)
    sigmas = shift / (shift + (1 / sigmas - 1))
    scale = (1 - sigmas[-1]) / (1 - 0.02)
    sigmas = 1 - (1 - sigmas) / scale
    return torch.cat((torch.from_numpy(sigmas), torch.zeros(1)))


def prepare_sampling_sigmas(model, identity, latent_image, sigmas):
    """Correct Qwen Base's full native-simple schedule; preserve other schedules."""
    if identity.family not in ("qwen-image", "qwen-image-2.1") or (
        identity.variant and identity.variant.lower() in {"turbo", "distilled"}
    ):
        return sigmas
    if sigmas.ndim != 1 or sigmas.numel() < 3:
        return sigmas

    from comfy.samplers import calculate_sigmas

    steps = sigmas.numel() - 1
    native = calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps)
    if not torch.equal(sigmas, native.to(device=sigmas.device, dtype=sigmas.dtype)):
        return sigmas
    if identity.family == "qwen-image":
        image_tokens = original_qwen_image_tokens(latent_image)
    else:
        if latent_image.ndim != 4 or latent_image.shape[1] != 64:
            raise GuidanceError(
                "DSCI_CONDITIONING_MISMATCH",
                "Qwen 2.1 sampling requires the native adapted 64-channel image latent.",
            )
        image_tokens = latent_image.shape[-2] * latent_image.shape[-1]
    return qwen_sigmas(steps, image_tokens).to(device=sigmas.device, dtype=sigmas.dtype)
