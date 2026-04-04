# scaling.py
"""Strength scaling strategies for Kinamix DSCI concept embeddings.

Three strategies for smooth concept strength control:
  - SLERP: Spherical interpolation (norm-preserving rotation)
  - Ortho: Orthogonal projection decomposition (concept isolation)
  - V-Only: Value-only scaling via model attention patch
"""

import copy

import torch
import torch.nn.functional as F


def slerp(t: float, v0: torch.Tensor, v1: torch.Tensor) -> torch.Tensor:
    """Spherical linear interpolation between v0 and v1.

    Interpolates along the great circle on the hypersphere, preserving
    vector magnitude. Falls back to linear interpolation when vectors
    are nearly parallel (angle < 1e-6) to avoid division by zero.

    Args:
        t: Interpolation factor, 0.0 = v0, 1.0 = v1
        v0: Start vector(s), shape [..., D]
        v1: End vector(s), shape [..., D]

    Returns:
        Interpolated vector(s), same shape as inputs
    """
    v0_norm = torch.nn.functional.normalize(v0, dim=-1)
    v1_norm = torch.nn.functional.normalize(v1, dim=-1)

    dot = (v0_norm * v1_norm).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot)

    # Fallback to lerp for near-parallel vectors
    sin_omega = torch.sin(omega)
    near_parallel = sin_omega.abs() < 1e-6

    # SLERP coefficients
    coeff_v0 = torch.sin((1.0 - t) * omega) / sin_omega
    coeff_v1 = torch.sin(t * omega) / sin_omega

    # Lerp coefficients for fallback
    coeff_v0 = torch.where(near_parallel, torch.ones_like(coeff_v0) * (1.0 - t), coeff_v0)
    coeff_v1 = torch.where(near_parallel, torch.ones_like(coeff_v1) * t, coeff_v1)

    # Interpolate direction, then scale magnitude
    mag = v0.norm(dim=-1, keepdim=True) * (1.0 - t) + v1.norm(dim=-1, keepdim=True) * t
    direction = coeff_v0 * v0_norm + coeff_v1 * v1_norm

    return direction * mag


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


def apply_slerp(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Apply concept embedding using spherical interpolation (SLERP).

    For concept token positions, interpolates on the hypersphere between
    the mean text token direction and the trained concept token direction.
    Preserves vector magnitude — softmax responds to angular changes more
    gradually than magnitude changes.

    strength=0.0 → concept positions = text mean direction (no concept)
    strength=1.0 → concept positions = original trained tokens (full concept)
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        # Text reference: mean of text token embeddings
        text_mean = cond_tensor.mean(dim=1, keepdim=True)  # [B, 1, D]
        text_ref = text_mean.expand(-1, num_concept, -1)  # [B, N, D]

        # Concept tokens broadcast to batch
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        # SLERP between text reference and concept tokens
        scaled_concept = slerp(strength, text_ref, tokens)

        # Append to text conditioning
        combined = torch.cat([cond_tensor, scaled_concept], dim=1)

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result


def ortho_scale(
    t: float, text_ref: torch.Tensor, concept: torch.Tensor
) -> torch.Tensor:
    """Scale only the perpendicular (concept-unique) component.

    Decomposes concept into parallel (shared with text) and perpendicular
    (unique to concept) components relative to text_ref. Returns:
        text_ref + t * perpendicular

    At t=0: pure text reference. At t=1: text + concept's unique contribution.
    """
    dot_ct = (concept * text_ref).sum(dim=-1, keepdim=True)
    dot_tt = (text_ref * text_ref).sum(dim=-1, keepdim=True).clamp(min=1e-8)
    parallel = (dot_ct / dot_tt) * text_ref
    perp = concept - parallel
    return text_ref + t * perp


def apply_ortho(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Apply concept embedding using orthogonal projection decomposition.

    Decomposes each concept token into the component parallel to the text
    mean direction and the component perpendicular to it. Scales only the
    perpendicular (concept-unique) component.

    strength=0.0 → concept positions = text mean (no unique concept signal)
    strength=1.0 → concept positions = text mean + full perpendicular component
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        text_mean = cond_tensor.mean(dim=1, keepdim=True)
        text_ref = text_mean.expand(-1, num_concept, -1)

        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        scaled_concept = ortho_scale(strength, text_ref, tokens)

        combined = torch.cat([cond_tensor, scaled_concept], dim=1)

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result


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


def make_gated_attn_replace(num_concept: int, strength: float):
    """Create an attention replacement that gates concept tokens post-softmax.

    Replaces the full attention computation. After softmax, concept token
    attention weights are multiplied by strength and the distribution is
    renormalized. This gives perfectly linear concept strength control:
    strength=0.5 means concept tokens receive 50% of their normal attention mass.

    Compatible with ComfyUI's model.set_model_attn2_replace().

    Args:
        num_concept: Number of concept token positions at end of K/V sequence
        strength: Gating factor for concept attention (0.0 = no concept, 1.0 = full)

    Returns:
        Callable(q, k, v, extra_options) → output tensor
    """
    def gated_attn(q, k, v, extra_options):
        # Standard attention scores
        scale = q.shape[-1] ** -0.5
        scores = torch.bmm(q, k.transpose(-1, -2)) * scale
        attn_weights = F.softmax(scores, dim=-1)

        # Gate concept token attention weights
        if num_concept > 0 and strength < 1.0:
            attn_weights = attn_weights.clone()
            attn_weights[:, :, -num_concept:] *= strength
            # Renormalize so weights sum to 1
            attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-8)

        # Weighted sum of values
        out = torch.bmm(attn_weights, v)
        return out

    return gated_attn


def prepare_gated(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Prepare conditioning for Post-Softmax Gating model patch.

    Appends concept tokens at FULL strength (no scaling here — the model
    patch handles attention gating). Stores metadata the patch needs:
        kinamix_num_concept: int — number of concept token positions
        kinamix_gated_strength: float — strength for attention gating

    Must be paired with KinamixGatedPatch on the model pathway.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        combined = torch.cat([cond_tensor, tokens], dim=1)

        metadata["kinamix_num_concept"] = num_concept
        metadata["kinamix_gated_strength"] = strength

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result
