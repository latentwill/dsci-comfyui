"""Original Qwen Image's packed-token velocity normalization (not Qwen 2.1)."""

import torch

from .errors import GuidanceError


def image_tokens(latent):
    """Native 16-channel image latents pack each 2x2 patch into 64 features."""
    if (
        latent.ndim not in (4, 5)
        or latent.shape[0] < 1
        or latent.shape[1] != 16
        or (latent.ndim == 5 and latent.shape[2] != 1)
        or min(latent.shape[-2:]) < 2
        or any(size % 2 for size in latent.shape[-2:])
    ):
        raise GuidanceError(
            "DSCI_CONDITIONING_MISMATCH",
            "Original Qwen sampling requires [B,16,H,W] or [B,16,1,H,W] "
            "image latents with positive even spatial dimensions.",
        )
    return (latent.shape[-2] // 2) * (latent.shape[-1] // 2)


def compose_normalized(plan, predictions, x, sigma):
    """Compose true-CFG in velocity space, returning ComfyUI's denoised x0."""
    image_tokens(x)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    sample = x.to(dtype=dtype)
    sigma = torch.as_tensor(sigma, device=x.device, dtype=dtype)
    if sigma.numel() not in (1, x.shape[0]):
        raise GuidanceError("DSCI_CONDITIONING_MISMATCH", "Qwen sigma must be scalar or per batch.")
    sigma = sigma.reshape(-1, *([1] * (x.ndim - 1)))
    nonzero = sigma != 0
    safe_sigma = torch.where(nonzero, sigma, torch.ones_like(sigma))
    conditional = torch.zeros_like(sample)
    negative = None
    for branch in plan.branches:
        prediction = predictions[branch.key]
        if prediction.shape != x.shape or prediction.device != x.device:
            raise ValueError("Prediction branches must match the latent shape and device.")
        velocity = (sample - prediction.to(dtype=dtype)) / safe_sigma
        if branch.key == "negative":
            negative = velocity
        else:
            conditional.add_(velocity, alpha=branch.coefficient / plan.text_cfg)
    if negative is None:
        raise ValueError("Original Qwen true-CFG requires the negative prediction.")
    guided = negative + plan.text_cfg * (conditional - negative)
    batch, channels = x.shape[:2]
    height, width = x.shape[-2:]

    def patch_norm(velocity):
        patches = velocity.reshape(batch, channels, height // 2, 2, width // 2, 2)
        return torch.linalg.vector_norm(patches, dim=(1, 3, 5), keepdim=True)

    ratio = patch_norm(conditional) / patch_norm(guided).clamp(min=1e-8)
    normalized = (
        guided.reshape(batch, channels, height // 2, 2, width // 2, 2) * ratio
    ).reshape_as(x)
    result = sample - safe_sigma * torch.where(nonzero, normalized, guided)
    return result.to(dtype=x.dtype)
