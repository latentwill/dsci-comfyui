"""Family-specific conditioning boundaries. Inputs and model weights stay untouched."""

from __future__ import annotations

import torch

from .artifacts import GuidanceArtifact
from .errors import GuidanceError

WIDTHS = {
    "qwen-image": 3584,
    "qwen-image-2.1": 4096,
    "krea2": 30720,
    "flux2-klein-9b": 12288,
    "z-image": 2560,
    "anima": 1024,
}
_UNSUPPORTED = {
    "area",
    "mask",
    "strength",
    "start_percent",
    "end_percent",
    "timestep_start",
    "timestep_end",
    "clip_start_percent",
    "clip_end_percent",
    "control",
    "hooks",
    "gligen",
    "model_conds",
    "reference_latents",
    "reference_latents_text_embeds",
    "reference_latents_method",
    "image_slots",
    "clip_vision_outputs",
    "unclip_conditioning",
    "concat_latent_image",
    "concat_mask",
    "txt_ids",
    "cross_attn_mask",
    "encoder_hidden_states_mask",
    "attention_mask_img_shape",
    "cross_attn_controlnet",
    "noise_concat",
}
_GUIDANCE_HOOKS = (
    "sampler_cfg_function",
    "sampler_pre_cfg_function",
    "sampler_post_cfg_function",
    "sampler_calc_cond_batch_function",
    "model_function_wrapper",
)


def mismatch(message):
    return GuidanceError(
        "KEF_CONDITIONING_MISMATCH",
        message,
        fix="Connect original global text conditioning from the model's native text encoder.",
    )


def validate_options(options):
    if not isinstance(options, dict):
        raise GuidanceError("KEF_MODEL_UNSUPPORTED", "MODEL is missing ComfyUI model_options.")
    conflicts = [key for key in _GUIDANCE_HOOKS if options.get(key)]
    if conflicts:
        raise GuidanceError(
            "KEF_GUIDANCE_CONFLICT",
            "KEF owns prediction composition; conflicting hooks: " + ", ".join(conflicts),
            fix="Connect MODEL before the competing guidance patch.",
        )


def validate_conditioning(conditioning, family, name="Positive"):
    if not isinstance(conditioning, (list, tuple)) or len(conditioning) != 1:
        raise mismatch(f"{name} must contain one global conditioning entry.")
    item = conditioning[0]
    if not isinstance(item, (list, tuple)) or len(item) != 2:
        raise mismatch(f"{name} must contain a [tensor, metadata] pair.")
    tensor, metadata = item
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.layout != torch.strided
        or tensor.device.type == "meta"
        or tensor.ndim != 3
        or tensor.shape[-1] != WIDTHS[family]
        or min(tensor.shape[:2]) < 1
        or not tensor.is_floating_point()
        or not bool(torch.isfinite(tensor).all())
    ):
        raise mismatch(
            f"{name} needs finite {family} conditioning shaped (B, S, {WIDTHS[family]})."
        )
    if not isinstance(metadata, dict):
        raise mismatch(f"{name} metadata must be a dictionary.")
    unsupported = sorted(_UNSUPPORTED.intersection(metadata))
    if unsupported:
        raise mismatch(f"{name} uses unsupported conditioning: {', '.join(unsupported)}.")
    mask = metadata.get("attention_mask")
    if mask is not None:
        if (
            not isinstance(mask, torch.Tensor)
            or mask.layout != torch.strided
            or mask.device.type == "meta"
            or tuple(mask.shape) != tuple(tensor.shape[:2])
            or not bool(((mask == 0) | (mask == 1)).all())
            or not bool((mask.sum(dim=1) > 0).all())
        ):
            raise mismatch(
                f"{name} attention_mask must be a binary (B, S) mask with visible text in every row."
            )
    if family == "anima":
        ids, weights = metadata.get("t5xxl_ids"), metadata.get("t5xxl_weights")
        if (
            not isinstance(ids, torch.Tensor)
            or ids.ndim != 1
            or not ids.numel()
            or ids.dtype not in (torch.int32, torch.int64)
            or bool((ids < 0).any())
            or not isinstance(weights, torch.Tensor)
            or weights.shape != ids.shape
            or not weights.is_floating_point()
            or not bool(torch.isfinite(weights).all())
        ):
            raise mismatch(
                f"{name} Anima conditioning needs native t5xxl_ids and t5xxl_weights; raw and adapted features have the same width."
            )
    elif "t5xxl_ids" in metadata or "t5xxl_weights" in metadata:
        raise mismatch(f"{name} contains Anima tokenizer metadata for a different model family.")


def prepare_conditioning(conditioning, family):
    """Prepare only active guidance; zero effect returns the native baseline path."""
    tensor, original = conditioning[0]
    metadata = dict(original)
    mask = metadata.get("attention_mask")
    if family in ("krea2", "z-image") and mask is not None:
        visible = mask.bool()
        counts = visible.sum(dim=1)
        if not bool((counts == counts[0]).all()):
            raise mismatch(
                "Batched prompts with unequal visible text lengths must be sampled separately."
            )
        if not bool(visible.all()):
            tensor = tensor[visible.to(tensor.device)].reshape(
                tensor.shape[0], -1, tensor.shape[-1]
            )
        # These endpoints don't consume masked padding. Removing the redundant
        # mask also avoids Lumina2 counting tokens across the whole batch.
        metadata.pop("attention_mask")
    if family == "flux2-klein-9b" and tensor.shape[1] < 512:
        # Match Flux2.extra_conds BEFORE appending, so the bank never displaces
        # native padding and text position IDs continue after the padded prompt.
        padding = 512 - tensor.shape[1]
        tensor = torch.nn.functional.pad(tensor, (0, 0, padding, 0))
        if mask is not None:
            metadata["attention_mask"] = torch.nn.functional.pad(mask, (padding, 0))
    return [[tensor, metadata]]


def endpoint_tokens(artifact: GuidanceArtifact, tensor):
    tokens = artifact.tokens
    if artifact.family == "krea2":
        tokens = tokens.reshape(artifact.num_tokens, 12 * 2560)
    tokens = tokens.to(device=tensor.device, dtype=tensor.dtype)
    if not bool(torch.isfinite(tokens).all()):
        raise GuidanceError(
            "KEF_ARTIFACT_INVALID",
            "Embedding overflows the conditioning dtype.",
            fix="Use a higher-precision model/text encoding.",
        )
    return tokens.unsqueeze(0).expand(tensor.shape[0], -1, -1)


def append_conditioning(conditioning, artifact):
    if artifact.family == "anima":
        # Native extra_conds must adapt the raw Qwen features first.
        return conditioning
    tensor, metadata = conditioning[0]
    copied = dict(metadata)
    tokens = endpoint_tokens(artifact, tensor)
    if copied.get("attention_mask") is not None:
        mask = copied["attention_mask"]
        copied["attention_mask"] = torch.cat(
            (mask, mask.new_ones((mask.shape[0], tokens.shape[1]))), dim=1
        )
    return [[torch.cat((tensor, tokens), dim=1), copied]]


def append_anima_processed(conditions, artifact):
    """Append after process_conds has run Anima's adapter, without any hooks.

    Copy only branch dictionaries. Native padding is retained, and the adapter
    never sees the concept bank. This creates no state requiring cleanup.
    """
    from comfy.conds import CONDRegular

    output = []
    for condition in conditions:
        model_conds = condition.get("model_conds", {})
        cross = model_conds.get("c_crossattn")
        tensor = getattr(cross, "cond", None)
        if (
            "t5xxl_ids" in model_conds
            or not isinstance(tensor, torch.Tensor)
            or tensor.ndim != 3
            or tensor.shape[-1] != 1024
            or tensor.shape[1] < 512
            or not torch.is_inference_mode_enabled()
        ):
            raise mismatch(
                "Anima's native inference adapter has not produced padded post-adapter conditioning."
            )
        updated = dict(model_conds)
        updated["c_crossattn"] = CONDRegular(
            torch.cat((tensor, endpoint_tokens(artifact, tensor)), dim=1)
        )
        output.append({**condition, "model_conds": updated})
    return output
