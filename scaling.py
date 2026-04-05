# scaling.py
"""Strength scaling strategies for Kinamix DSCI concept embeddings.

Strategies for smooth concept strength control:
  - apply_noise_corrupt: Primary strategy — noise corruption for Qwen embeddings
  - V-Only: Value-only scaling via model attention patch (attn2)
  - Gated attn1: K-scaling in joint attention (MMDiT compatible)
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



# Reference text token count from training previews (~15 text tokens).
# Token repetition targets this ratio of concept:text.
_REF_TEXT_LEN = 15


def _apply_concept_tint(cond_tensor, concept_tokens, tint_strength):
    """Proximity-based concept tinting: tint each text token with its nearest
    concept token based on cosine similarity.

    Text tokens angularly close to a concept token get tinted with THAT
    specific concept token. Distant text tokens are left untouched.
    Preserves per-concept-token specificity (color grading, film grain, etc.)
    unlike mean-based tinting which averages out distinctive features.

    Preserves token magnitude — only rotates direction.
    """
    import torch.nn.functional as F

    # concept_tokens: [num_concept, D]
    # cond_tensor: [B, seq_len, D]
    num_concept = concept_tokens.shape[0]

    # Normalize concept tokens for cosine similarity
    concept_normed = F.normalize(concept_tokens, dim=-1)  # [num_concept, D]

    result = cond_tensor.clone()

    for b in range(cond_tensor.shape[0]):
        text_tokens = cond_tensor[b]  # [seq_len, D]
        text_normed = F.normalize(text_tokens, dim=-1)  # [seq_len, D]

        # Cosine similarity: each text token vs each concept token
        # [seq_len, num_concept]
        sims = text_normed @ concept_normed.T

        # For each text token, find nearest concept token
        max_sims, nearest_idx = sims.max(dim=-1)  # [seq_len], [seq_len]

        # Proximity gate: only tint tokens with positive similarity
        # Sigmoid gate centered at sim=0.1 with temperature=0.1
        # Tokens with sim>0.2 get strong tinting, sim<0 get none
        gates = torch.sigmoid((max_sims - 0.1) / 0.1)  # [seq_len]

        # Gather the nearest concept token for each text token
        nearest_concepts = concept_tokens[nearest_idx]  # [seq_len, D]
        nearest_normed = F.normalize(nearest_concepts, dim=-1)  # [seq_len, D]

        # Original magnitudes
        orig_norms = text_tokens.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        # Tint: add nearest concept direction, gated by proximity
        gate_scale = (gates * tint_strength).unsqueeze(-1)  # [seq_len, 1]
        tinted = text_tokens + gate_scale * nearest_normed * orig_norms

        # Restore original magnitudes (direction-only change)
        tinted_norms = tinted.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        tinted = tinted * (orig_norms / tinted_norms)

        result[b] = tinted

    return result


def apply_noise_corrupt(
    conditioning: list,
    embedding: dict,
    strength: float,
    seed: int = 42,
    curve: float = 1.25,
    prompt_adapt: bool = False,
    concept_tint: float = 0.0,
) -> list:
    """Apply concept embedding with noise corruption for smooth strength control.

    strength (0-1): How much of the concept's angular direction is preserved.
      Controls directional corruption via norm-matched Gaussian noise.
      strength=1.0 → original concept direction (full concept).
      strength=0.0 → no concept tokens (baseline).

    prompt_adapt: When True, automatically applies proximity tinting scaled
      by prompt length. Short prompts (<=15 text tokens) get no tinting.
      Long prompts get increasing tint to compensate for attention dilution.
      Auto tint = (text_len / ref_len - 1) * 0.5, capped at 3.0.

    concept_tint (0-5): Manual proximity tinting override. Overrides
      prompt_adapt when > 0. Each text token is tinted by its nearest
      concept token based on cosine similarity. Advanced control.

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
        # Proximity tinting: tint text tokens with nearest concept token.
        # Auto-scaled by prompt length (prompt_adapt) or manual (concept_tint).
        tint = concept_tint
        if tint <= 0 and prompt_adapt:
            text_len = cond_tensor.shape[1]
            ratio = text_len / _REF_TEXT_LEN
            if ratio > 1.0:
                tint = min(1.0, (ratio - 1.0) * 0.5)

        if tint > 0:
            concept_tokens_raw = embedding["tokens"].to(
                dtype=cond_tensor.dtype, device=cond_tensor.device
            )
            cond_tensor = _apply_concept_tint(cond_tensor, concept_tokens_raw, tint)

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




def prepare_double_block_steering(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Prepare conditioning for Double Block Patch.

    Stores concept tokens and strength in metadata. The concept tokens
    are NOT appended to conditioning — they're injected as residuals
    directly into the model's hidden states via set_model_patch("double_block").

    Must be paired with KinamixDoubleBlockPatch on the model pathway.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    for i, (cond_tensor, metadata) in enumerate(result):
        metadata["kinamix_db_concept_tokens"] = embedding["tokens"]
        metadata["kinamix_db_strength"] = strength
        result[i] = (cond_tensor, metadata)
    return result


def make_double_block_patch(concept_tokens, strength: float, block_start: float = 0.0, block_end: float = 1.0, block_index: int = 0, num_blocks: int = 19):
    """Create a double_block replacement patch for a specific block index.

    Registered via set_model_patch_replace("double_block", "dit", block_index).
    Calls the original block, then adds concept mean direction as a scaled
    residual to every image token. Bypasses softmax entirely.

    The residual is divided by the number of active blocks so the total
    injection across the network is bounded by `strength * mean_norm`,
    not `num_blocks * strength * mean_norm`.

    Args:
        concept_tokens: Concept embedding tokens, shape [num_concept, D]
        strength: Injection strength (0.0 = none, 1.0 = full residual)
        block_start: Fraction of blocks to start injection (0.0 = first block)
        block_end: Fraction of blocks to end injection (1.0 = last block)
        block_index: Which block this patch replaces
        num_blocks: Total number of double blocks in the model

    Returns:
        Callable(args, extra_args) → output_dict
    """
    import torch.nn.functional as F

    # Precompute concept mean direction (normalized)
    concept_mean = concept_tokens.mean(dim=0)  # [D]
    concept_dir = F.normalize(concept_mean.unsqueeze(0), dim=-1)  # [1, D]

    # Check block range at creation time
    block_frac = block_index / max(num_blocks - 1, 1)
    in_range = block_frac >= block_start and block_frac <= block_end

    # Count active blocks in range for normalization
    active_blocks = sum(
        1 for i in range(num_blocks)
        if (i / max(num_blocks - 1, 1)) >= block_start
        and (i / max(num_blocks - 1, 1)) <= block_end
    )
    per_block_strength = strength / max(active_blocks, 1)

    call_count = [0]

    def patch(args, extra_args):
        """Block replacement patch. Calls original block, then adds concept residual."""
        out = extra_args["original_block"](args)

        if strength < 1e-6 or not in_range:
            return out

        img = out["img"]

        call_count[0] += 1
        if call_count[0] <= 3:
            print(f"[Kinamix Double Block] PATCH FIRED #{call_count[0]}: "
                  f"block={block_index}/{num_blocks}, img={list(img.shape)}, "
                  f"per_block_strength={per_block_strength:.5f}")
        elif call_count[0] == 4:
            print(f"[Kinamix Double Block] (suppressing further logs)")

        # Project concept direction to img hidden dim if needed
        img_dim = img.shape[-1]
        concept_d = concept_dir.shape[-1]

        if img_dim == concept_d:
            c_dir = concept_dir.to(device=img.device, dtype=img.dtype)
        elif img_dim < concept_d:
            c_dir = F.normalize(concept_dir[:, :img_dim], dim=-1).to(
                device=img.device, dtype=img.dtype
            )
        else:
            padded = torch.zeros(1, img_dim, device=img.device, dtype=img.dtype)
            padded[:, :concept_d] = concept_dir.to(device=img.device, dtype=img.dtype)
            c_dir = F.normalize(padded, dim=-1)

        # Scale residual by mean token norm so injection is proportional
        # to the hidden state scale at this layer. Divided by active_blocks
        # so total injection across network is bounded.
        img_norms = img.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        mean_norm = img_norms.mean()

        residual = per_block_strength * c_dir * mean_norm
        out["img"] = img + residual

        return out

    return patch


def make_post_input_patch(concept_tokens, strength: float):
    """Create a post_input patch that injects concept direction after input projection.

    Fires ONCE before any transformer blocks. Adds concept mean direction
    as a scaled residual to every image token in the projected space.
    No compounding — single injection point.

    Args:
        concept_tokens: Concept embedding tokens, shape [num_concept, D]
        strength: Injection strength (0.0 = none, 1.0 = full residual)

    Returns:
        Callable(h, extra_args) → h
        where h is a dict {"img": tensor, "txt": tensor, "img_ids": ..., "txt_ids": ...}
    """
    import torch.nn.functional as F

    concept_mean = concept_tokens.mean(dim=0)
    concept_dir = F.normalize(concept_mean.unsqueeze(0), dim=-1)  # [1, D]

    fired = [False]

    def patch(h, extra_args):
        if strength < 1e-6:
            return h

        img = h["img"]

        if not fired[0]:
            fired[0] = True
            print(f"[Kinamix Post Input] PATCH FIRED: img={list(img.shape)}, "
                  f"strength={strength:.3f}")

        img_dim = img.shape[-1]
        concept_d = concept_dir.shape[-1]

        if img_dim == concept_d:
            c_dir = concept_dir.to(device=img.device, dtype=img.dtype)
        elif img_dim < concept_d:
            c_dir = F.normalize(concept_dir[:, :img_dim], dim=-1).to(
                device=img.device, dtype=img.dtype
            )
        else:
            padded = torch.zeros(1, img_dim, device=img.device, dtype=img.dtype)
            padded[:, :concept_d] = concept_dir.to(device=img.device, dtype=img.dtype)
            c_dir = F.normalize(padded, dim=-1)

        img_norms = img.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        mean_norm = img_norms.mean()

        residual = strength * c_dir * mean_norm
        h["img"] = img + residual

        return h

    return patch


def make_activation_steering_patch(concept_tokens, strength: float):
    """Create an attn1 output patch that adds concept residual via proximity.

    For each token in the attention output, computes cosine similarity to
    each concept token. Tokens close to a concept token get steered toward
    that specific concept token. Distant tokens are left untouched.

    This is proximity tinting but operating on the MODEL'S internal
    representations at every transformer block, not just raw conditioning.
    The representations evolve through the network, so "nearby" changes
    at each layer.

    Args:
        concept_tokens: Concept embedding tokens, shape [num_concept, D]
        strength: How much to steer nearby tokens (0.0 = none, 1.0 = full)

    Returns:
        Callable(output, extra_options) → output tensor
    """
    import torch.nn.functional as F

    # Precompute normalized concept tokens for similarity
    # Shape: [num_concept, D]
    concept_normed = F.normalize(concept_tokens, dim=-1)
    call_count = [0]

    def patch(output, extra_options):
        if strength < 1e-6:
            return output

        call_count[0] += 1
        if call_count[0] <= 3:
            print(f"[Kinamix Activation Steering] PATCH FIRED #{call_count[0]}: "
                  f"output={list(output.shape)}, strength={strength:.3f}")
        elif call_count[0] == 4:
            print(f"[Kinamix Activation Steering] (suppressing further logs)")

        out_dim = output.shape[-1]
        concept_d = concept_normed.shape[-1]

        # Handle dim mismatch: use min of both dims
        use_dim = min(out_dim, concept_d)
        c_normed = F.normalize(concept_normed[:, :use_dim], dim=-1).to(
            device=output.device, dtype=output.dtype
        )

        # Flatten batch dims for similarity computation
        orig_shape = output.shape
        flat = output.reshape(-1, out_dim)  # [B*seq, D]
        flat_normed = F.normalize(flat[:, :use_dim], dim=-1)  # [B*seq, use_dim]

        # Cosine similarity: each output token vs each concept token
        # [B*seq, num_concept]
        sims = flat_normed @ c_normed.T

        # For each token, find nearest concept token and similarity
        max_sims, nearest_idx = sims.max(dim=-1)  # [B*seq]

        # Proximity gate: sigmoid centered at 0.1, temperature 0.1
        gates = torch.sigmoid((max_sims - 0.1) / 0.1)  # [B*seq]

        # Get nearest concept direction for each token (in full output dim)
        if out_dim <= concept_d:
            nearest_dirs = concept_normed[nearest_idx, :out_dim].to(
                device=output.device, dtype=output.dtype
            )
        else:
            nearest_full = concept_normed[nearest_idx].to(
                device=output.device, dtype=output.dtype
            )
            nearest_dirs = torch.zeros(flat.shape[0], out_dim,
                                       device=output.device, dtype=output.dtype)
            nearest_dirs[:, :concept_d] = nearest_full
        nearest_dirs = F.normalize(nearest_dirs, dim=-1)

        # Scale residual by token magnitude and gate
        token_norms = flat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        gate_scale = (gates * strength).unsqueeze(-1)  # [B*seq, 1]
        residual = gate_scale * nearest_dirs * token_norms

        result = flat + residual
        return result.reshape(orig_shape)

    return patch
