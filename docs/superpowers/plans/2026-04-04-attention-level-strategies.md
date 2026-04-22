# Attention-Level Strength Strategies — V3 Proposals

**Date:** 2026-04-04
**Status:** Ready for implementation
**Prereq:** Research log experiments 1-11 (all conditioning-space approaches exhausted)

---

## Why We're Here

11 experiments across 5 iterations of noise corruption have demonstrated that conditioning-space approaches face a fundamental barrier: softmax attention has a hard angular threshold for concept tokens. Either the concept direction is present enough for softmax to lock on (full effect), or it isn't (baseline).

Hybrid v6 (text-mean + noise bump) is still awaiting testing and may thread the needle. But parallel to that test, these three approaches intervene **at or after** the attention computation, bypassing softmax's direction-only sensitivity entirely. If hybrid v6 also fails, these become the primary path forward.

---

## Approach 1: Dual KV Scaling on attn1

### What

Extend the existing Gated attn1 patch (Experiment 11) by scaling BOTH K and V vectors for concept token positions, not just K.

### Why K-only failed (Experiment 11)

K-scaling alone reduces attention logits but can't eliminate attention:
```
logit_j = q · (s * k_j) / √d = s * (q · k_j / √d)
```
At s=0: logit=0 → exp(0)/Z = 1/seq_len per concept token. With 5 concept tokens out of ~37, that's ~13% baseline attention. Since V vectors remain at full strength (norm ~3.1), even this uniform attention produces a strong concept contribution:
```
concept_contribution = Σ (1/37) * v_concept ≈ 0.13 * v_concept_mean
```
At norm 3.1, 13% contribution is enough to dominate the output.

### Why K+V fixes it

Adding V-scaling creates a double suppression:
```
concept_contribution = Σ attention(s) * s * v_concept
```
At s=0: attention = 1/37 (uniform), V = 0 → contribution = 0. Exactly zero.
At s→0+: attention ≈ 1/37 (still nearly uniform), V ≈ 0 → contribution ≈ 0. Near-zero.
At s=0.5: attention = softmax_response(0.5 * logit), V = 0.5 * v → moderate.
At s=1.0: attention = natural, V = full → normal behavior.

The response curve is approximately s × f(s) where f(s) is the softmax response (monotonically increasing from 1/seq_len to natural_weight). The product is smooth, starts at exactly zero, and monotonically increases to full.

### Math

```python
def patch(q, k, v, extra_options):
    k = k.clone()
    v = v.clone()
    if k.ndim == 4:  # [B, heads, seq, D]
        k[:, :, -num_concept:, :] *= strength
        v[:, :, -num_concept:, :] *= strength
    else:  # [B, seq, D]
        k[:, -num_concept:, :] *= strength
        v[:, -num_concept:, :] *= strength
    return (q, k, v)
```

### ComfyUI hook

`model.set_model_attn1_patch(patch_fn)` — same hook as existing Gated attn1.

### Reuses

`prepare_gated_attn1()` for conditioning prep (appends full tokens + stores metadata).

### Expected behavior

- s=0.00: baseline (V=0 guarantees zero concept contribution)
- s=0.25: subtle (low attention × low V = very small contribution)
- s=0.50: moderate (increasing attention × moderate V)
- s=0.75: strong (near-natural attention × strong V)
- s=1.00: full embedding

### Risk

The s² shape at the low end means 0-0.25 might compress to near-baseline. Could add a curve parameter to compensate: `effective = s^(1/curve)` where curve>1 expands the low end. But test linear first.

### Why this is different from V-Only (Experiment 4)

V-Only ZEROED K (k=0) and scaled V. This gave uniform attention at all strengths — the only variable was V magnitude. The problem: uniform attention to 5 concept tokens at s=0.5 with V at half strength still produced ~6.5% contribution from very high-norm vectors.

Dual KV SCALES K (k*=s). This means attention to concept tokens ALSO decreases with strength. At s=0.5, both attention weight AND value are halved. The double reduction is the key difference.

---

## Approach 2: Corridor-Gated KV (Novel)

### What

Per-token KV gating where each concept token gets an individual strength based on its "distinctiveness" — how different it is from the text conditioning. Inspired by the corridor width concept from the glamin vector geometry repo.

### Glamin corridor concept

In glamin, corridors define confidence regions around decision boundaries:
```yaml
corridors:
  - corridor_id: auth_boundary
    width: 0.08    # narrow = high conviction, sharp decision
  - corridor_id: auth_mfa_boundary
    width: 0.12    # wide = high uncertainty, fuzzy boundary
```

Width determines how much uncertainty is tolerated around the boundary. Narrow corridor = only the strongest signals pass. Wide corridor = all signals pass.

### Translation to concept tokens

Each of the 5 concept tokens has a different angular distance from the text-mean direction. Some tokens encode the most distinctive concept features (color grading, film grain) while others encode more generic features that overlap with text semantics.

**Corridor width = strength slider.** At low strength, only the most distinctive tokens get significant gate values. At high strength, all tokens pass through.

### Math

Step 1: Compute per-token distinctiveness in conditioning prep:
```python
text_mean = cond_tensor.mean(dim=1, keepdim=True)  # [B, 1, D]
cos_sim = F.cosine_similarity(tokens, text_mean, dim=-1)  # [B, 5]
distances = 1.0 - cos_sim  # higher = more distinctive, range [0, ~2]

# Normalize to [0, 1]
dist_max = distances.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
dist_normalized = distances / dist_max

# Corridor gate: threshold = (1 - strength)
# At strength=0.25: threshold=0.75, only top 25% distinctive tokens pass
# At strength=1.0: threshold=0, all tokens pass
threshold = 1.0 - strength
gates = sigmoid((dist_normalized - threshold) / temperature) * strength
# gates: [B, 5] — per-token scaling factors
```

Step 2: Apply per-token gates in attn1 patch:
```python
def patch(q, k, v, extra_options):
    k, v = k.clone(), v.clone()
    if k.ndim == 4:
        g = gates.view(1, 1, num_concept, 1)
        k[:, :, -n:, :] *= g
        v[:, :, -n:, :] *= g
    else:
        g = gates.view(1, num_concept, 1)
        k[:, -n:, :] *= g
        v[:, -n:, :] *= g
    return (q, k, v)
```

### Why this might work better than uniform Dual KV

With only 5 tokens, uniform KV scaling treats them identically. But concept tokens are NOT equally important. If token 3 encodes "cinematic color grading" (very distinctive, far from text-mean) and token 1 encodes "general scene composition" (closer to text), then:

- At strength=0.25: only token 3 gets a meaningful gate → model sees just the color grading
- At strength=0.50: tokens 3 and 4 active → color + texture
- At strength=0.75: tokens 2, 3, 4, 5 active → most of the concept
- At strength=1.00: all tokens at full → complete concept

This creates a natural "features in order of distinctiveness" progression. More perceptually smooth than uniform scaling because the most characteristic concept features appear first.

### Risk

With only 5 tokens, the quantile/threshold computation is coarse. Sigmoid temperature needs tuning — too sharp and it's binary per-token, too soft and it collapses to uniform scaling. Start with temperature=0.15.

Also, the "most distinctive" token might not correspond to the most perceptually important concept feature. This depends on how the DSCI training distributed semantic information across tokens.

### Needs

New conditioning prep function (`prepare_corridor_kv`) that computes gates and stores them. New patch function (`make_corridor_kv_attn1_patch`) that reads per-token gates. New node pair.

---

## Approach 3: Output-Level DFG via Multi-Conditioning

### What

Create TWO conditioning entries with complementary weights and let ComfyUI's native `calc_cond_batch` blend the model outputs at the denoiser level. This is fundamentally different from Experiment 9 (Concept CFG) which replaced the cfg_function.

### How it differs from Experiment 9

Experiment 9 used `set_model_sampler_cfg_function` which **replaces the entire CFG mechanism**. At concept_cfg=0, there was zero guidance (raw uncond output = noise). This was unfixable.

Output DFG uses ComfyUI's standard multi-conditioning system. Multiple conditioning entries in the positive conditioning list are processed independently by `calc_cond_batch`, which runs the model for each unique conditioning tensor and blends outputs weighted by their `strength` metadata value. Standard CFG (uncond + cfg * (cond - uncond)) applies AFTER the blend. The overall CFG mechanism is untouched.

### Math

Create two conditioning entries:
```
Entry A: (text_plus_concept_tensor, {"strength": s})       # seq_len = text + 5
Entry B: (text_only_tensor,         {"strength": 1.0 - s})  # seq_len = text
```

ComfyUI `calc_cond_batch` processing (different seq lengths → separate model passes):
```
ε_A = model(x_t, t, text_plus_concept)   # full concept prediction
ε_B = model(x_t, t, text_only)           # text-only prediction
ε_blended = s * ε_A + (1-s) * ε_B        # output-level weighted average
```

Then standard CFG:
```
ε_final = ε_uncond + cfg * (ε_blended - ε_uncond)
```

Expanding:
```
ε_final = ε_uncond + cfg * (s * ε_A + (1-s) * ε_B - ε_uncond)
        = ε_uncond + cfg * (ε_B - ε_uncond) + cfg * s * (ε_A - ε_B)
        = [standard text-guided output] + cfg * s * [concept delta]
```

The concept contribution is `cfg * s * (ε_A - ε_B)` — **perfectly linear in s**. No softmax anywhere in this expression. The concept delta (ε_A - ε_B) is computed by the model internally (where softmax IS involved), but our SCALING of that delta is pure linear interpolation of model outputs.

### Corridor enhancement (optional)

The concept delta `ε_A - ε_B` has varying magnitude across spatial positions in the latent. Some positions are strongly affected by the concept (high |delta|), others barely (low |delta|).

Apply corridor gating to the delta:
```python
delta = ε_A - ε_B
delta_mag = delta.norm(dim=1, keepdim=True)  # per-spatial-position magnitude
threshold = delta_mag.quantile(1.0 - strength)  # corridor width
gate = sigmoid((delta_mag - threshold) / temp)   # soft spatial mask
ε_blended = ε_B + gate * delta
```

At strength=0.25: only the top 25% strongest concept influences pass through (the spatial positions where the concept has the strongest opinion). This would give priority to the most characteristic concept features (color grading applied where it matters most) while suppressing low-importance areas.

This enhancement requires a `set_model_sampler_post_cfg_function` hook or a custom sampler wrapper, which adds complexity. Start with the basic weighted blend first.

### ComfyUI hook

No model patching needed. Pure conditioning manipulation:
```python
def execute(self, conditioning, embedding, strength):
    # Entry A: text + concept tokens, weighted by strength
    text_concept = deepcopy(conditioning)
    for i, (t, m) in enumerate(text_concept):
        tokens = embedding["tokens"].unsqueeze(0).expand(t.shape[0], -1, -1)
        combined = cat([t, tokens.to(t)], dim=1)
        m["strength"] = strength
        text_concept[i] = (combined, m)

    # Entry B: text only, weighted by (1 - strength)
    text_only = deepcopy(conditioning)
    for i, (t, m) in enumerate(text_only):
        m["strength"] = 1.0 - strength
        text_only[i] = (t, m)

    # ComfyUI processes both, blends outputs at denoiser level
    return (text_concept + text_only,)
```

### Cost

2x forward passes for positive conditioning (one per entry) + 1x for negative (standard CFG) = 3 total per step. Standard is 2 per step. **50% compute increase.**

### Risk

Depends on exact behavior of ComfyUI's `calc_cond_batch` with multiple entries of different sequence lengths. If ComfyUI batches them (requires same shape) instead of processing separately, the blend won't work correctly. Needs testing.

Also, the `strength` metadata key in ComfyUI conditioning might not behave as a simple output multiplier — it could be used differently in some sampler implementations. If the metadata key is wrong, try `"concat_latent_image_strength"` or wire through `ConditioningSetTimestepRange` with full range + area strength.

Fallback: if native multi-conditioning doesn't blend as expected, implement via a custom KSampler wrapper that explicitly runs two passes and blends.

---

## Implementation Priority

| Priority | Approach | Why | Effort |
|---|---|---|---|
| **1** | Dual KV Scaling | Simplest: 3 lines different from existing K-only patch. Addresses documented gap ("would need paired V-scaling"). | Very low — new patch fn + node |
| **2** | Output DFG | Guaranteed linear by construction. No attention patching. Tests whether ComfyUI multi-conditioning works as expected. | Low — single conditioning node |
| **3** | Corridor-Gated KV | Most novel but also most parameters to tune. Build on top of Dual KV if it shows promise. | Medium — new prep fn + patch fn + node pair |

Test Dual KV first. If it shows ANY gradient (even compressed), the mechanism works and Corridor KV is worth building. If Output DFG works, it's the cleanest mathematical solution regardless.

---

## Research References

**Attention output blending:**
- Attention Interpolation for Text-to-Image Diffusion (NeurIPS 2024) — inner/outer interpolation with beta-distribution timestep scheduling
- IP-Adapter (arXiv:2308.06721) — decoupled cross-attention with multiplicative output scaling (the production standard for smooth strength control)

**Post-softmax gating:**
- Gated Attention for LLMs (NeurIPS 2025 Oral, OpenReview 1b7whO4SfY) — sigmoid gate after SDPA
- DiG: Gated Linear Attention Diffusion (CVPR 2025) — linear attention with sigmoid gate, removes softmax entirely

**Concept blending:**
- FreeBlend (arXiv:2502.05606, Feb 2025) — staged latent blending with quadratic decay coefficient
- TP-Blend (arXiv:2601.08011, Jan 2025) — head-level attention reweighting for object-style pairing
- Differential Diffusion (CGF 2025) — per-pixel strength maps for spatially adaptive concept control

**Geometry:**
- glamin corridor concept — confidence regions around decision boundaries, width as a gate parameter
