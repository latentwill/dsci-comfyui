# scaling.py
"""Strength scaling strategies for Kinamix DSCI concept embeddings.

Strategies for smooth concept strength control:
  - V-Only: Value-only scaling via model attention patch
  - Gated: Post-softmax attention gating for linear strength control
"""

import copy

import torch
import torch.nn.functional as F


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
