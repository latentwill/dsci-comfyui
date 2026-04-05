# scaling.py
"""Strength scaling strategies for Kinamix DSCI concept embeddings.

Strategies for smooth concept strength control:
  - V-Only: Value-only scaling via model attention patch (attn2)
  - Noise Corrupt: Destroy concept direction with norm-matched noise
  - Gated attn1: K-scaling in joint attention (MMDiT compatible)
  - Output DFG: Multi-conditioning output-level blend (perfectly linear)
  - Output DFG Corrupt: Output DFG + noise corruption (double suppression)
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



def apply_noise_corrupt(
    conditioning: list,
    embedding: dict,
    strength: float,
    seed: int = 42,
    curve: float = 1.25,
) -> list:
    """Corrupt concept tokens with norm-matched Gaussian noise.

    strength=1.0: original concept tokens (full concept).
    strength=0.0: no concept tokens (identical to no-embedding gen).

    Three mechanisms work together:
    1. Power curve: `effective = strength^curve` maps slider to useful range.
       With curve=1.25 (default):
         slider 25% → effective 0.18 (just above noise floor)
         slider 50% → effective 0.42 (moderate sweet spot)
         slider 75% → effective 0.69 (strong)
         slider 100% → effective 1.0 (full)
    2. Direction corruption: noise destroys angular signature softmax locks onto
    3. Magnitude suppression: norms scale with effective strength so low-strength
       tokens are invisible to softmax

    Noise floor (0.15): below this effective threshold, tokens are skipped
    entirely. Noise-dominated tokens at visible magnitude create random
    colorful interference — better to produce baseline than random art.
    """
    _validate_dims(conditioning, embedding)

    # At zero strength, skip concept tokens entirely — identical to no embedding
    if strength < 1e-6:
        return copy.deepcopy(conditioning)

    # Apply power curve to map slider to useful range
    effective = strength ** curve

    # Noise floor: below this, noise-dominated tokens create colorful
    # interference rather than subtle concept. Skip entirely.
    if effective < 0.15:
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



def prepare_corridor_kv(
    conditioning: list,
    embedding: dict,
    strength: float,
    temperature: float = 0.15,
) -> list:
    """Prepare conditioning for Corridor-Gated KV model patch.

    Per-token gating based on cosine distance from text-mean direction.
    More distinctive tokens (further from text conditioning) get higher
    gates at lower strengths. Stores per-token gates in metadata.

    Must be paired with KinamixCorridorKVPatch on the model pathway.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        # Compute text-mean direction
        text_mean = cond_tensor.mean(dim=1, keepdim=True)  # [B, 1, D]

        # Per-token cosine distance from text-mean
        cos_sim = torch.nn.functional.cosine_similarity(tokens, text_mean, dim=-1)  # [B, num_concept]
        distances = 1.0 - cos_sim  # higher = more distinctive

        # Normalize to [0, 1]
        dist_max = distances.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
        dist_normalized = distances / dist_max

        # Corridor gate
        threshold = 1.0 - strength
        gates = torch.sigmoid((dist_normalized - threshold) / temperature) * strength

        combined = torch.cat([cond_tensor, tokens], dim=1)
        metadata["kinamix_num_concept"] = num_concept
        metadata["kinamix_corridor_gates"] = gates
        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result


def make_corridor_kv_attn1_patch(num_concept: int, gates: torch.Tensor):
    """Create an attn1 patch that gates concept tokens with per-token gates.

    Each concept token gets an individual gate value from the gates tensor.
    Scales BOTH K and V vectors per-token. Handles both 3D [B, seq, D]
    and 4D [B, heads, seq, D] tensors from MMDiT joint attention.

    Args:
        num_concept: Number of concept token positions at end of sequence
        gates: Per-token gate values, shape [B, num_concept]

    Returns:
        Callable(q, k, v, extra_options) -> (q, k, v)
    """
    def patch(q, k, v, extra_options):
        k = k.clone()
        v = v.clone()
        g = gates.to(device=k.device, dtype=k.dtype)
        if k.ndim == 4:
            g = g.view(g.shape[0], 1, num_concept, 1)
            k[:, :, -num_concept:, :] *= g
            v[:, :, -num_concept:, :] *= g
        else:
            g = g.view(g.shape[0], num_concept, 1)
            k[:, -num_concept:, :] *= g
            v[:, -num_concept:, :] *= g
        return (q, k, v)

    return patch


def apply_output_dfg(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Output DFG via multi-conditioning — perfectly linear concept strength.

    Creates two conditioning entries per input entry and returns them as a
    flat list. ComfyUI's calc_cond_batch processes each entry with a separate
    model pass and blends outputs weighted by their `strength` metadata:

        ε_blend = s * ε_concept + (1-s) * ε_text

    The concept contribution is cfg * s * (ε_concept - ε_text) — perfectly
    linear in s. No model patch required.

    Entry A: text + concept tokens, meta["strength"] = strength
    Entry B: text only,             meta["strength"] = 1.0 - strength

    At strength=0: only Entry B contributes (pure text).
    At strength=1: only Entry A contributes (full concept).

    Cost: ~50% more compute than single-conditioning strategies because two
    model passes are needed.
    """
    _validate_dims(conditioning, embedding)

    result = []
    num_concept = embedding["tokens"].shape[0]

    for cond_tensor, metadata in conditioning:
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        # Entry A: text + concept tokens at full strength
        meta_a = copy.deepcopy(metadata)
        combined = torch.cat([cond_tensor, tokens], dim=1)
        meta_a["strength"] = strength
        _extend_masks(meta_a, num_concept, cond_tensor.device, cond_tensor.dtype)
        result.append((combined, meta_a))

        # Entry B: text only, complementary strength
        meta_b = copy.deepcopy(metadata)
        meta_b["strength"] = 1.0 - strength
        result.append((cond_tensor.clone(), meta_b))

    return result


def apply_output_dfg_corrupt(
    conditioning: list,
    embedding: dict,
    strength: float,
    seed: int = 42,
) -> list:
    """Output DFG + Noise Corruption — double suppression for clean low-end.

    Combines Output DFG multi-conditioning with noise corruption of concept
    tokens in Entry A. A single strength slider drives both:

        Entry A: text + noise_corrupt(concept, strength), weight = strength
        Entry B: text only,                                weight = 1 - strength

    At low strength, two independent mechanisms suppress the concept:
    1. Noise corruption degrades the angular signature softmax locks onto
    2. Output DFG blend weight reduces Entry A's contribution to final output

    This eliminates the colorful noise bleed that standalone noise corruption
    produces at low-mid strength: even if corrupted tokens create colorful
    artifacts in Entry A's model pass, the low blend weight suppresses them.

    No power curve or noise floor needed — the Output DFG blend weight
    handles low-end suppression naturally.

    At strength=0: returns conditioning unchanged (pure text baseline).
    At strength=1: Entry A has uncorrupted concept tokens at full blend weight.
    Cost: ~50% more compute (two model passes per denoising step).
    """
    _validate_dims(conditioning, embedding)

    if strength < 1e-6:
        return copy.deepcopy(conditioning)

    result = []
    num_concept = embedding["tokens"].shape[0]

    for cond_tensor, metadata in conditioning:
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        # Noise corruption of concept tokens (same as apply_noise_corrupt
        # but without power curve or noise floor)
        gen = torch.Generator(device=tokens.device)
        gen.manual_seed(seed)
        noise = torch.randn(tokens.shape, generator=gen, dtype=tokens.dtype, device=tokens.device)
        token_norms = tokens.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        noise_norms = noise.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        noise = noise * (token_norms / noise_norms)

        # Direction corruption: blend concept toward random noise
        corrupted = strength * tokens + (1.0 - strength) * noise
        # Magnitude suppression: scale norms down so low-strength tokens
        # are invisible to softmax
        corrupted = corrupted * strength

        # Entry A: text + corrupted concept tokens
        meta_a = copy.deepcopy(metadata)
        combined = torch.cat([cond_tensor, corrupted], dim=1)
        meta_a["strength"] = strength
        _extend_masks(meta_a, num_concept, cond_tensor.device, cond_tensor.dtype)
        result.append((combined, meta_a))

        # Entry B: text only, complementary strength
        meta_b = copy.deepcopy(metadata)
        meta_b["strength"] = 1.0 - strength
        result.append((cond_tensor.clone(), meta_b))

    return result

