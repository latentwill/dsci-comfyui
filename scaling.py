# scaling.py
"""Strength scaling strategies for Kinamix DSCI concept embeddings.

Strategies for smooth concept strength control:
  - V-Only: Value-only scaling via model attention patch (attn2)
  - Timestep Schedule: Concept active for a portion of denoising steps
  - Noise Corrupt: Destroy concept direction with norm-matched noise
  - Gated attn1: K-scaling in joint attention (MMDiT compatible)
  - Latent Blend: Interpolate between concept/no-concept sampler outputs
  - Concept CFG: Override sampler CFG for concept-specific guidance
"""

import copy

import torch


def _validate_dims(conditioning, embedding):
    """Validate embedding dim matches conditioning dim. Raises ValueError on mismatch."""
    if conditioning:
        emb_dim = embedding["tokens"].shape[-1]
        cond_dim = conditioning[0][0].shape[-1]
        if emb_dim != cond_dim:
            encoder = embedding.get("encoder", "unknown")
            raise ValueError(
                f"Embedding dim {emb_dim} ({encoder}) doesn't match "
                f"conditioning dim {cond_dim} — this embedding was "
                f"trained for a different encoder"
            )


def _extend_masks(metadata, num_concept, device, dtype):
    """Extend attention masks for concept token positions."""
    for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
        if mask_key in metadata:
            mask = metadata[mask_key]
            ones = torch.ones(
                mask.shape[0], num_concept, dtype=mask.dtype, device=mask.device
            )
            metadata[mask_key] = torch.cat([mask, ones], dim=1)


def prepare_v_only(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Prepare conditioning for V-Only model patch.

    Appends concept tokens at FULL strength (no scaling here — the model
    patch handles V blending). Stores metadata the patch needs:
        kinamix_num_concept: int — number of concept token positions
        kinamix_v_only_strength: float — strength for V interpolation

    Must be paired with KinamixVOnlyPatch on the model pathway.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        combined = torch.cat([cond_tensor, tokens], dim=1)

        metadata["kinamix_num_concept"] = num_concept
        metadata["kinamix_v_only_strength"] = strength

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result


def make_v_only_attn_patch(num_concept: int, strength: float):
    """Create an attention patch function for V-Only concept scaling.

    Returns a function compatible with ComfyUI's model.set_model_attn2_patch().
    The patch:
      1. Zeros concept K vectors → softmax routes based on text only
      2. Scales concept V vectors by strength → linear concept contribution

    Args:
        num_concept: Number of concept token positions at end of sequence
        strength: V scaling factor (0.0 = no concept, 1.0 = full concept)

    Returns:
        Callable(q, k, v, extra_options) → (q, k, v)
    """
    call_count = [0]

    def patch(q, k, v, extra_options):
        call_count[0] += 1
        if call_count[0] <= 5:
            print(f"[Kinamix V-Only] PATCH FIRED #{call_count[0]}: "
                  f"q={list(q.shape)}, k={list(k.shape)}, v={list(v.shape)}, "
                  f"num_concept={num_concept}, strength={strength:.3f}, "
                  f"extra_options_keys={list(extra_options.keys()) if isinstance(extra_options, dict) else type(extra_options)}")
        elif call_count[0] == 6:
            print(f"[Kinamix V-Only] (suppressing further logs, patch is firing)")

        k = k.clone()
        v = v.clone()

        # Zero concept keys → text-equivalent routing (uniform attention)
        k[:, -num_concept:, :] = 0

        # Scale concept values
        v[:, -num_concept:, :] *= strength

        return (q, k, v)

    return patch


def apply_timestep_schedule(
    conditioning: list,
    embedding: dict,
    start_percent: float,
    end_percent: float,
) -> list:
    """Append concept tokens and restrict them to a denoising timestep range.

    Concept tokens are appended at full strength. ComfyUI's sampler respects
    start_percent/end_percent in conditioning metadata — the concept is only
    active during that portion of denoising.

    Early steps control composition/structure. Late steps control texture/detail.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        combined = torch.cat([cond_tensor, tokens], dim=1)

        metadata["start_percent"] = start_percent
        metadata["end_percent"] = end_percent

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result


def apply_noise_corrupt(
    conditioning: list,
    embedding: dict,
    strength: float,
    seed: int,
) -> list:
    """Corrupt concept tokens with norm-matched Gaussian noise.

    strength=1.0: original concept tokens (full concept).
    strength=0.0: pure noise (concept direction destroyed).

    Unlike interpolation toward text-mean (which preserves cosine similarity),
    noise DESTROYS the directional signature that softmax locks onto.
    """
    _validate_dims(conditioning, embedding)

    # At zero strength, skip concept tokens entirely — identical to no embedding
    if strength < 1e-6:
        return copy.deepcopy(conditioning)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        gen = torch.Generator(device=tokens.device)
        gen.manual_seed(seed)
        noise = torch.randn(tokens.shape, generator=gen, dtype=tokens.dtype, device=tokens.device)
        token_norms = tokens.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        noise_norms = noise.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        noise = noise * (token_norms / noise_norms)

        corrupted = strength * tokens + (1.0 - strength) * noise

        combined = torch.cat([cond_tensor, corrupted], dim=1)

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result


def prepare_gated_attn1(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Prepare conditioning for Gated attn1 model patch.

    Appends concept tokens at FULL strength. Stores metadata the
    attn1 patch needs to identify and gate concept positions.
    Must be paired with KinamixGatedAttn1Patch on the model pathway.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        combined = torch.cat([cond_tensor, tokens], dim=1)

        metadata["kinamix_num_concept"] = num_concept
        metadata["kinamix_gated_attn1_strength"] = strength

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result


def make_gated_attn1_patch(num_concept: int, strength: float):
    """Create an attn1 patch that gates concept tokens via K-scaling.

    Scales concept K vectors by strength. Handles both 3D [B, seq, D]
    and 4D [B, heads, seq, D] tensors from MMDiT joint attention.

    K-scaling is safer than attention replacement for joint attention
    where image self-attention must not be disrupted.
    """
    def patch(q, k, v, extra_options):
        k = k.clone()

        if k.ndim == 4:
            k[:, :, -num_concept:, :] *= strength
        else:
            k[:, -num_concept:, :] *= strength

        return (q, k, v)

    return patch


def apply_latent_blend(
    base_latent: dict,
    concept_latent: dict,
    strength: float,
) -> dict:
    """Blend two latent tensors for concept strength control.

    output = (1 - strength) * base + strength * concept

    Used with two KSampler passes: one with concept embedding, one without.
    Guaranteed linear artistic control.
    """
    result = {k: v for k, v in base_latent.items() if k != "samples"}
    result["samples"] = (1.0 - strength) * base_latent["samples"] + strength * concept_latent["samples"]
    return result


def make_concept_cfg_function(concept_cfg: float):
    """Create a sampler CFG function that uses concept_cfg for guidance.

    Overrides KSampler's cfg_scale with concept_cfg. When paired with
    the DFG node (positive=text+concept, negative=text-only), the guidance
    direction IS the concept contribution, and concept_cfg controls how
    aggressively the sampler pursues it.

    CFG formula: output = uncond + concept_cfg * (cond - uncond)
    """
    def cfg_function(args):
        cond = args["cond_denoised"]
        uncond = args["uncond_denoised"]
        return uncond + concept_cfg * (cond - uncond)

    return cfg_function
