# scaling.py
"""Strength scaling strategies for Kinamix DSCI concept embeddings.

Strategies for smooth concept strength control:
  - V-Only: Value-only scaling via model attention patch (attn2)
  - Timestep Schedule: Concept active for a portion of denoising steps
  - Noise Corrupt: Destroy concept direction with norm-matched noise
  - Gated attn1: K-scaling in joint attention (MMDiT compatible)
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
    strength: float,
) -> list:
    """Schedule concept tokens for the final portion of denoising steps.

    strength controls what fraction of denoising includes concept:
      strength=0.0 → no concept (text-only for entire denoise)
      strength=0.25 → concept in last 25% of steps (texture/detail only)
      strength=0.50 → concept in last 50% of steps (moderate)
      strength=0.75 → concept in last 75% (strong, includes some structure)
      strength=1.0 → concept for entire denoise (full influence)

    Concept activates from the END, not the start. This gives smooth
    control because late steps have diminishing structural impact:
    - Last 25%: only texture/surface detail
    - Last 50%: moderate structural influence
    - Last 75%: significant composition control
    - 100%: full concept drives everything

    Returns multiple conditioning entries so text guidance is always present.
    """
    _validate_dims(conditioning, embedding)

    # At zero strength, return text-only — identical to no-embedding gen
    if strength < 1e-6:
        return copy.deepcopy(conditioning)

    # Concept active from (1 - strength) to 1.0
    concept_start = 1.0 - strength
    concept_end = 1.0

    result = []
    num_concept = embedding["tokens"].shape[0]

    for cond_tensor, metadata in conditioning:
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        # Entry 1: text+concept, active during scheduled window
        concept_meta = copy.deepcopy(metadata)
        combined = torch.cat([cond_tensor.clone(), tokens], dim=1)
        concept_meta["start_percent"] = concept_start
        concept_meta["end_percent"] = concept_end
        _extend_masks(concept_meta, num_concept, cond_tensor.device, cond_tensor.dtype)
        result.append((combined, concept_meta))

        # Entry 2: text-only, active BEFORE the concept window
        if concept_start > 1e-6:
            before_meta = copy.deepcopy(metadata)
            before_meta["start_percent"] = 0.0
            before_meta["end_percent"] = concept_start
            result.append((cond_tensor.clone(), before_meta))

    return result


def apply_noise_corrupt(
    conditioning: list,
    embedding: dict,
    strength: float,
    seed: int,
    curve: float = 3.0,
) -> list:
    """Corrupt concept tokens with norm-matched Gaussian noise.

    strength=1.0: original concept tokens (full concept).
    strength=0.0: no concept tokens (identical to no-embedding gen).

    The `curve` parameter applies a power curve to spread the useful
    range across the full slider. Softmax locks onto directional signal
    at ~50% concept mix, so linear interpolation compresses the useful
    range. With curve=3.0 (default):
      slider 25% → 1.6% concept in mix (very subtle)
      slider 50% → 12.5% concept in mix (light)
      slider 75% → 42% concept in mix (moderate sweet spot)
      slider 100% → 100% concept (full)

    Two mechanisms work together:
    1. Direction corruption: noise destroys angular signature softmax locks onto
    2. Magnitude suppression: norms scale with effective strength so low-strength
       tokens are invisible to softmax (no "random concept" interference zone)
    """
    _validate_dims(conditioning, embedding)

    # At zero strength, skip concept tokens entirely — identical to no embedding
    if strength < 1e-6:
        return copy.deepcopy(conditioning)

    # Apply power curve to spread useful range across full slider
    effective = strength ** curve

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

        # Direction corruption: blend concept toward random noise
        corrupted = effective * tokens + (1.0 - effective) * noise
        # Magnitude suppression: scale norms down so low-strength tokens
        # are invisible to softmax (small q·k → uniform attention → no effect).
        # Without this, noise tokens at full norm act as "random concepts."
        corrupted = corrupted * effective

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



def make_concept_cfg_function(concept_cfg: float):
    """Create a sampler CFG function with independent concept guidance scaling.

    Wiring: Use with KinamixApplyEmbedding or DFG on the POSITIVE input.
    The NEGATIVE input should be a standard negative/empty prompt (NOT DFG negative).

    KSampler computes:
      cond_denoised   = model(text + concept)   [from positive]
      uncond_denoised = model(empty/negative)    [from negative]

    Standard CFG: uncond + cfg * (cond - uncond)

    This node rescales using concept_cfg instead of the KSampler cfg slider,
    giving direct denoiser-level control over how strongly the model pursues
    the concept+text direction.

    concept_cfg=0.0  → uncond output (no guidance)
    concept_cfg=1.0  → minimal guidance
    concept_cfg=3.5  → standard (matches Flux default)
    concept_cfg=7.0+ → amplified guidance

    For best results, keep KSampler cfg at 1.0 and use concept_cfg as the
    sole guidance control.
    """
    def cfg_function(args):
        cond = args["cond_denoised"]
        uncond = args["uncond_denoised"]
        return uncond + concept_cfg * (cond - uncond)

    return cfg_function
