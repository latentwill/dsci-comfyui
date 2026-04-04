# Next-Gen Strength Scaling — Breaking the Softmax Binary

**Date:** 2026-04-04
**Status:** Proposal
**Prerequisite reading:** `strength-mechanism.md`, `strength-scaling-strategies.md`

---

## Why Everything So Far Is Binary

All three conditioning-space approaches (SLERP, Ortho, DFG/Linear) and the V-Only model patch share a single root cause for their binary behavior. Understanding this precisely is necessary before proposing solutions.

### The Softmax Competition Problem

Softmax attention computes:

```
attention_weight_j = exp(q · k_j / √d) / Σ_i exp(q · k_i / √d)
```

This is a **competition** — tokens compete for attention mass based on their **angular similarity** to the query. The denominator normalizes everything, so absolute magnitude cancels out.

DSCI concept tokens (5 tokens, norm ~3.1, dim 3584) have a **fundamentally different direction** from text tokens in embedding space. The angular distance between concept tokens and text tokens is large — likely near-orthogonal or beyond. This means:

1. **Any token that points in the concept direction wins a fixed share of attention**, regardless of its magnitude
2. Magnitude scaling (DFG linear) doesn't change direction → cosine similarity = 1.0 at all strengths → same attention allocation
3. SLERP rotates direction, but the concept direction is so far from text that even a 25% rotation (strength=0.25) already crosses the "attention capture threshold" where softmax locks on
4. Ortho scales the perpendicular component, which IS the concept's directional identity — but even a small perpendicular component creates enough angular deviation for softmax to capture

### Why SLERP Shows Binary at 0.25

The angle θ between text-mean and concept tokens is likely 60-90°. SLERP at t=0.25 rotates 15-22° toward the concept direction. Softmax attention has a **sharp sigmoid-like response** to angular differences: there's a narrow "corridor" (borrowing Glamin's term) where attention transitions from ignoring to capturing. Once you're past ~10-15° of rotation toward a distinctive direction, softmax locks on. The transition zone is extremely narrow relative to the full 0-90° range.

### Why V-Only Shows Binary

The current V-Only implementation zeros concept K vectors:

```python
k[:, -num_concept:, :] = 0
```

This doesn't make concept tokens invisible. Zero K vectors produce `q · 0 = 0` for all queries. After softmax, they receive `exp(0) / Z` attention weight. If text tokens have positive Q·K scores (which they do — text keys align with queries), then `exp(0) < exp(positive)`, so concept tokens get LESS attention than text. But they still get a **fixed, non-trivial fraction**. With 5 concept tokens out of 20 total, this could be 10-20% of total attention mass going to concept positions.

Then `V * strength` scales what those positions contribute. But even at low strength, 10-20% of the output vector being partially concept-derived may be enough to trigger the concept — especially given that DSCI concept V values are likely high-magnitude and directionally distinctive.

**Critical implementation concern:** If `set_model_attn2_patch` isn't firing on all attention layers for the target architecture (Qwen-Image uses double-stream MMDiT blocks, not standard UNet cross-attention), the concept tokens are at FULL conditioning strength because `prepare_v_only()` appends them unscaled. The strength metadata only takes effect if the patch runs. This should be verified with debug prints in the patch function to confirm it's being called.

---

## Strategy 1: Pre-Softmax Attention Logit Bias (Highest Confidence)

### Core Idea

Instead of modifying conditioning tensors or V values, add an **additive bias** to the attention logit scores for concept token positions **before softmax**. This directly controls how much attention mass flows to concept tokens.

### Why This Works (Mathematical Guarantee)

Softmax IS responsive to additive shifts in logit space. This is not a hypothesis — it's the definition of softmax:

```
With bias b applied to concept positions:
  w_concept = exp(s_concept + b) / (Σ_text exp(s_text) + Σ_concept exp(s_concept + b))
           = exp(b) · exp(s_concept) / (Σ_text exp(s_text) + exp(b) · Σ_concept exp(s_concept))
```

- When `b → -∞`: concept attention → 0 (fully invisible)
- When `b = 0`: normal attention (full concept)
- Intermediate b: **smooth, continuous** transition guaranteed by the smoothness of exp()

The mapping from strength ∈ [0, 1] to bias:

```python
# Option A: Log mapping (multiplicative scaling of attention)
bias = log(strength + eps)  # strength=1 → bias=0, strength→0 → bias→-∞

# Option B: Logit mapping (sigmoid-like response)
bias = alpha * log(strength / (1 - strength + eps))  # alpha controls sensitivity

# Option C: Linear bias with tuned range (simplest)
bias = beta * (strength - 1.0)  # beta controls how negative bias goes at strength=0
# e.g., beta=10 → strength=0 gives bias=-10, strength=1 gives bias=0
```

Option C is recommended for initial testing because it's simplest to tune and debug. Beta=10 should give a useful range (exp(-10) ≈ 0.00005 effectively zeroes attention).

### Implementation via `attn2_output_patch` or Custom Attention

ComfyUI's `set_model_attn2_patch` receives `(q, k, v, extra_options)` and returns `(q, k, v)` — this modifies **inputs** to attention but doesn't access the attention scores themselves. To manipulate attention logits, we need a deeper hook.

**Option A: Attention Replace** — Use `set_model_attn2_replace()` to replace the entire attention computation for concept-bearing layers. This gives full control over the attention computation including pre-softmax score manipulation.

```python
import torch
import torch.nn.functional as F

def make_logit_bias_attn(num_concept, strength, block_idx):
    """Replace attention computation with logit-biased version."""
    # Pre-compute bias once
    bias = 10.0 * (strength - 1.0)  # beta=10, adjustable

    def custom_attn(q, k, v, extra_options):
        # Standard attention scores
        scale = q.shape[-1] ** -0.5
        scores = torch.bmm(q, k.transpose(-1, -2)) * scale

        # Apply negative bias to concept token positions (last num_concept keys)
        scores[:, :, -num_concept:] += bias

        # Softmax and weighted sum
        attn_weights = F.softmax(scores, dim=-1)
        out = torch.bmm(attn_weights, v)
        return out

    return custom_attn
```

**Option B: K-vector scaling with direction preservation** — A simpler approach that works within `attn2_patch`: instead of zeroing K vectors, scale them such that their dot product with Q is reduced by a controlled amount.

```python
def make_k_scale_patch(num_concept, strength):
    """Scale concept K vectors to control attention score magnitude."""
    # strength=1 → scale=1 (normal), strength=0 → scale=0 + large negative offset
    def patch(q, k, v, extra_options):
        k = k.clone()
        # Scale concept key magnitude to reduce Q·K scores
        # This reduces the logit, which softmax IS responsive to
        k[:, -num_concept:, :] *= strength

        # BUT: this alone won't work because direction is preserved
        # We need to also add noise to break directional coherence
        if strength < 1.0:
            noise_scale = (1.0 - strength) * k[:, -num_concept:, :].norm(dim=-1, keepdim=True)
            noise = torch.randn_like(k[:, -num_concept:, :]) * noise_scale * 0.5
            k[:, -num_concept:, :] += noise

        return (q, k, v)
    return patch
```

### Advantages

- **Mathematically guaranteed smooth**: exp(linear) = smooth
- **Works with any attention implementation**: not architecture-dependent
- **Zero additional passes**: modifies attention within existing forward pass
- **Full 0-1 range**: not compressed like DFG's 0.01-0.05

### Risks

- `set_model_attn2_replace` may not be available or may have a different function signature on MMDiT architectures — needs verification against ComfyUI source
- If using flash attention, direct score manipulation isn't possible (flash attention fuses the entire QKV→output). Would need to disable flash attention for concept-bearing layers

---

## Strategy 2: Post-Softmax Attention Gating + Renormalization

### Core Idea

After softmax computes attention weights, multiply concept token weights by strength, then renormalize. This directly controls what fraction of attention mass goes to concept tokens.

### Why This Works

Post-softmax gating is a linear operation on the attention distribution:

```
w'_concept = strength * w_concept
w'_text = w_text  (unchanged)
w'' = w' / sum(w')  # renormalize to sum to 1
```

At strength=0: all concept attention mass redistributes to text tokens. At strength=1: normal attention. At strength=0.5: concept tokens get half their normal attention weight (then text tokens absorb the difference via renormalization).

This is **guaranteed linear** because it's a direct multiplicative scaling of the attention distribution, followed by renormalization. No softmax involved in the scaling step — softmax has already fired.

### Implementation via `attn2_output_patch`

ComfyUI's `attn2_output_patch` receives the **output** of the attention computation. But we need to intervene BETWEEN softmax and the V-weighted sum. This means we need `attn2_replace` again, or we need to decompose the output.

**Alternative: Decompose via two attention passes** (still single model forward):

```python
def make_gated_attn(num_concept, strength):
    """Gated attention: scale concept contribution post-softmax."""

    def custom_attn(q, k, v, extra_options):
        scale = q.shape[-1] ** -0.5
        scores = torch.bmm(q, k.transpose(-1, -2)) * scale
        attn_weights = F.softmax(scores, dim=-1)

        # Gate concept attention weights
        gate = torch.ones_like(attn_weights)
        gate[:, :, -num_concept:] = strength
        attn_weights = attn_weights * gate

        # Renormalize
        attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-8)

        out = torch.bmm(attn_weights, v)
        return out

    return custom_attn
```

### Advantages

- **Perfectly linear by construction**: direct multiplicative control
- **Intuitive**: strength=0.5 means concept gets 50% of its normal attention influence
- **No concern about direction/magnitude**: operates after softmax has resolved competition

### Risks

- Same implementation concerns as Strategy 1 (needs attention replace, flash attention compatibility)
- Renormalization redistributes concept attention to ALL text tokens equally — this might cause subtle artifacts where text tokens that were originally low-attention gain disproportionate weight

---

## Strategy 3: Timestep-Scheduled Token Injection (Zero Extra Cost)

### Core Idea

Instead of including concept tokens at reduced strength for ALL denoising steps, include them at **full strength for a fraction of steps**. At strength=0.5 over 50 denoising steps, concept tokens are present for 25 steps and absent for 25 steps. The concept's influence is controlled by WHEN and HOW MANY steps include it.

### Why This Works

Diffusion denoising is an iterative process where different timesteps control different aspects of the image. Early steps (high noise) establish global composition and structure. Late steps (low noise) refine details and textures. By controlling which steps include the concept, you control which aspects of the image are influenced.

This completely sidesteps the softmax problem — at any given step, the concept is either fully on or fully off. The smooth gradation comes from the ACCUMULATION across steps.

### Implementation

```python
def make_timestep_scheduler(total_steps, strength, schedule="linear"):
    """Determine which timesteps include concept tokens.

    Schedules:
        linear: evenly spaced across all steps
        early: prioritize early steps (composition influence)
        late: prioritize late steps (detail influence)
        random: stochastic per-step inclusion
    """
    num_active = int(round(total_steps * strength))

    if schedule == "linear":
        # Evenly distributed
        if num_active == 0:
            return set()
        indices = torch.linspace(0, total_steps - 1, num_active).long()
        return set(indices.tolist())

    elif schedule == "early":
        # First N steps (maximum compositional influence)
        return set(range(num_active))

    elif schedule == "late":
        # Last N steps (maximum detail influence)
        return set(range(total_steps - num_active, total_steps))

    elif schedule == "random":
        # Stochastic — different per generation but consistent within one
        perm = torch.randperm(total_steps)[:num_active]
        return set(perm.tolist())
```

The node would need to know the current timestep to decide whether to include concept tokens. This can be done by:

1. **Conditioning callback**: Store the schedule in conditioning metadata, and have a model patch that checks the current step number and zeros concept tokens on inactive steps
2. **Sampler integration**: Use a custom sampler callback (if ComfyUI exposes this) to swap conditioning per-step

### Advantages

- **Zero extra computation**: Same cost as current approach
- **Works with any model architecture**: Only modifies conditioning, no attention hooks
- **Artistically controllable**: Different schedules produce different effects (early=composition, late=detail)
- **Binary per-step eliminates the softmax problem entirely**: No intermediate strength values at any given step

### Risks

- **Temporal coherence**: Switching concept on/off between steps might cause inconsistency in the denoising trajectory, producing artifacts or reduced quality
- **Step count dependency**: Effectiveness depends on having enough steps for meaningful fractions (e.g., strength=0.1 with 20 steps = 2 active steps, which is coarse)
- **Schedule sensitivity**: The optimal schedule may be concept-dependent and require experimentation

---

## Strategy 4: Noise-Calibrated Concept Corruption

### Core Idea (Glamin-Inspired: Corridor Widening)

Borrowing from Glamin's concept of "corridors" — confidence regions around decision boundaries — the problem is that the corridor between "no concept" and "full concept" in attention space is zero-width. We can **widen** this corridor by injecting calibrated noise into concept token K vectors.

Instead of scaling magnitude or rotating direction (both of which preserve the concept's directional identity that softmax locks onto), we **corrupt** the concept's directional signal with noise. At high noise, the concept token directions become random — softmax can't consistently route attention to them because they point everywhere. At zero noise, the original concept direction is preserved.

### Why This Works

Softmax attention to a concept token depends on `q · k_concept`. If we add noise to k_concept:

```
k_noisy = k_concept + σ · noise
q · k_noisy = q · k_concept + σ · (q · noise)
```

The second term is a random variable with mean 0 and variance proportional to σ². When σ is large relative to ‖k_concept‖, the signal-to-noise ratio drops below 1 and the concept token's attention score becomes dominated by noise — effectively random, which softmax treats as uninformative (similar to uniform attention to those positions).

The key insight: noise changes the **effective direction** of concept tokens per-head and per-query, preventing the consistent directional alignment that causes softmax lock-on.

### Implementation

```python
def make_noise_corruption_patch(num_concept, strength):
    """Corrupt concept token K vectors with calibrated noise."""

    def patch(q, k, v, extra_options):
        if strength >= 1.0:
            return (q, k, v)

        k = k.clone()
        concept_k = k[:, -num_concept:, :]

        # Noise scale inversely proportional to strength
        # At strength=0: noise overwhelms signal (SNR → 0)
        # At strength=1: no noise (SNR → ∞)
        concept_norm = concept_k.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        # SNR = strength / (1 - strength), solve for noise_scale:
        # noise_scale = concept_norm * (1 - strength) / (strength + eps)
        noise_scale = concept_norm * (1.0 - strength) / (strength + 1e-4)

        noise = torch.randn_like(concept_k) * noise_scale
        k[:, -num_concept:, :] = concept_k + noise

        # Also scale V by strength for additional control
        v = v.clone()
        v[:, -num_concept:, :] *= strength

        return (q, k, v)

    return patch
```

### Advantages

- **Addresses the actual mechanism**: Disrupts directional coherence, which is what softmax responds to
- **Works within `attn2_patch`**: No need for attention replacement — just modifies K and V inputs
- **Stochastic but bounded**: Noise creates natural variation but the SNR mapping provides deterministic average behavior
- **Combines K corruption with V scaling**: Belt-and-suspenders approach

### Risks

- **Non-deterministic**: Same prompt + seed will produce slightly different results at intermediate strengths (though averaging over attention heads mitigates this)
- **Noise calibration**: The SNR mapping needs tuning. Too much noise at moderate strengths may overshoot; too little may still show binary behavior
- **May need per-layer calibration**: Different attention layers may have different K magnitude distributions

---

## Strategy 5: Dual Cross-Attention (True IP-Adapter Pattern)

### Core Idea

The real IP-Adapter doesn't put image tokens in the same K/V sequence as text tokens. It runs a **completely separate cross-attention** computation with its own projection weights, then additively blends the outputs:

```
output = text_cross_attn(q, k_text, v_text) + strength * image_cross_attn(q, k_image, v_image)
```

The concept tokens never compete with text tokens in softmax because they're in a different attention computation entirely. Strength scales the OUTPUT of the concept attention, which is a purely linear operation.

### Why This Works

By running separate attention, the concept-vs-text competition problem is eliminated. Each attention computation normalizes independently. The blending happens in output space, where addition is linear and strength scales proportionally.

This is **the gold standard** for image-prompt conditioning. The reason we didn't start here is complexity — it requires separate K/V projection weights for concept tokens. But we can approximate it.

### Implementation (Approximate: Shared Projections)

Instead of training separate projection weights, we can simulate dual cross-attention using the model's existing projections:

```python
def make_dual_crossattn_patch(num_concept, strength):
    """Separate concept and text attention paths, blend outputs."""

    def custom_attn(q, k, v, extra_options):
        # Split text and concept
        k_text = k[:, :-num_concept, :]
        v_text = v[:, :-num_concept, :]
        k_concept = k[:, -num_concept:, :]
        v_concept = v[:, -num_concept:, :]

        scale = q.shape[-1] ** -0.5

        # Text attention (independent softmax)
        scores_text = torch.bmm(q, k_text.transpose(-1, -2)) * scale
        attn_text = F.softmax(scores_text, dim=-1)
        out_text = torch.bmm(attn_text, v_text)

        # Concept attention (independent softmax)
        scores_concept = torch.bmm(q, k_concept.transpose(-1, -2)) * scale
        attn_concept = F.softmax(scores_concept, dim=-1)
        out_concept = torch.bmm(attn_concept, v_concept)

        # Linear blend
        return out_text + strength * out_concept

    return custom_attn
```

### Advantages

- **Proven pattern**: This is exactly how IP-Adapter works, and IP-Adapter has smooth strength control
- **Perfectly linear**: Output blending is addition — no softmax involvement in the scaling
- **Full 0-1 range**: strength=0 means zero concept contribution, strength=1 means full, everything in between scales linearly
- **No noise, no stochasticity**: Deterministic and reproducible

### Risks

- **Requires `attn2_replace`**: Must replace the entire attention computation, not just modify inputs
- **Flash attention incompatibility**: Two separate attention passes can't use fused flash attention
- **Shared projection weights**: The model's K/V projections were trained with text and concept tokens together, so splitting them post-projection may produce suboptimal concept attention patterns. In IP-Adapter, concept tokens have their own learned projections.
- **Additive blending may over-amplify**: At strength=1.0, the output is text_attn + concept_attn, not a weighted average. May need normalization: `out_text + strength * out_concept / (1 + strength)`

---

## Strategy 6: CFG-Space Decomposition (Expensive but Provably Correct)

### Core Idea

Three denoiser forward passes per step to decompose text guidance and concept guidance in noise/velocity space:

```
v_final = v_uncond + cfg_text · (v_text - v_uncond) + cfg_concept · (v_concept - v_text)
```

This operates in the space where the sampler actually makes decisions (predicted velocity/noise), completely bypassing the conditioning-space softmax problem.

### Why This Works

Each pass uses full-strength conditioning internally (no reduced-strength tokens for softmax to struggle with). The decomposition happens in output space, where subtraction isolates the concept's contribution and multiplication by cfg_concept is perfectly linear.

This is mathematically equivalent to classifier-free guidance applied twice: once for text, once for concept.

### Implementation

This requires a custom sampler or cfg_guider in ComfyUI, not a conditioning/model node:

```python
class KinamixCFGDecomp:
    """Three-pass concept decomposition in noise space.

    Pass 1: text+concept conditioning → v_concept
    Pass 2: text-only conditioning → v_text
    Pass 3: unconditional (empty prompt) → v_uncond

    v_final = v_uncond + text_cfg * (v_text - v_uncond) + concept_cfg * (v_concept - v_text)
    """
    # ... sampler/guider implementation
```

### Cost Mitigation

- **Caching**: v_uncond can be cached across steps if the unconditional conditioning is constant (which it is)
- **Selective application**: Only decompose for early/important timesteps, use standard guidance for refinement steps
- **Distillation**: Train a lightweight adapter that predicts the decomposed output from a single pass (future work)

With caching, this reduces from 3x to 2x cost. With selective application (e.g., decompose for first 30% of steps, standard for rest), effective cost is ~1.3-1.5x.

### Advantages

- **Provably correct**: Linear in concept_cfg by construction
- **Full range with extrapolation**: concept_cfg > 1.0 amplifies concept, < 0 inverts it
- **Architecture-agnostic**: Works with any model, any attention implementation
- **No patching complexity**: Doesn't hook into attention internals

### Risks

- **Compute cost**: Even with mitigation, 50-100% more expensive than single-pass
- **Requires sampler-level integration**: Can't be a simple conditioning or model node — needs custom guidance function
- **May conflict with other guidance modifications**: ControlNet, IP-Adapter, etc. also modify the guidance pipeline

---

## Numerical Verification (Simulated)

Ran a simulation with 15 text tokens + 5 concept tokens (dim=128, concept norms ~3.1, text/concept cosine similarity ~0.17). Results confirm which strategies actually break the binary:

### Strategy 1: Pre-Softmax Logit Bias ✅ SMOOTH

```
strength=0.00: concept_attn_mass=0.0000
strength=0.25: concept_attn_mass=0.0001
strength=0.50: concept_attn_mass=0.0014
strength=0.75: concept_attn_mass=0.0172
strength=1.00: concept_attn_mass=0.1755
```

**Verdict:** Continuous and monotonic. Response is compressed toward the high end with beta=10 — most change happens between 0.75-1.0. **Reduce beta to 5-7** to spread the usable range more evenly, or use a non-linear mapping like `bias = beta * log(strength + eps)`.

### Strategy 2: Post-Softmax Gating ✅ BEST LINEARITY

```
strength=0.00: concept_attn_mass=0.0000
strength=0.25: concept_attn_mass=0.0505
strength=0.50: concept_attn_mass=0.0962
strength=0.75: concept_attn_mass=0.1376
strength=1.00: concept_attn_mass=0.1755
```

**Verdict:** Nearly perfectly linear. The attention mass scales almost exactly proportionally with strength (0.05 ≈ 0.25 × 0.18). This is the most predictable and artist-friendly response curve. **Clear winner for linearity.**

### Strategy 4: Noise Corruption ⚠️ NEEDS REWORK

```
strength=0.00: concept_attn_mass=1.0000  ← WRONG: noise explodes, steals ALL attention
strength=0.25: concept_attn_mass=1.0000  ← still exploding
strength=0.50: concept_attn_mass=0.9462
strength=0.75: concept_attn_mass=0.3173
strength=1.00: concept_attn_mass=0.1755
```

**Verdict:** The SNR formula `noise_scale = norm * (1-s) / (s+eps)` produces extremely large noise at low strength. Large random K vectors get large absolute dot products with queries, which exp() amplifies — noise tokens DOMINATE attention instead of being ignored. **Must cap noise scale** or use a different corruption strategy (e.g., replace concept K with text-mean K, not add noise).

### Strategy 5: Dual Cross-Attention ⚠️ NEEDS NORMALIZATION

```
strength=0.25: concept_contrib/total_norm=0.9186  ← concept overwhelms text
strength=0.50: concept_contrib/total_norm=0.9714
strength=1.00: concept_contrib/total_norm=0.9893
```

**Verdict:** With separate softmax, concept tokens get 100% of concept-path attention (no competition). This makes concept output much stronger than in shared attention. Even s=0.25 produces a large concept contribution. **Fix: normalize concept output by its expected attention mass in shared attention**, or use `output = text_out * (1-s) + concept_blended * s` instead of additive blending.

### DFG Linear (KNOWN BROKEN — CONFIRMED)

```
strength=0.25: concept_attn_mass=0.2466, K_cos_sim_to_full=1.0000
strength=0.50: concept_attn_mass=0.2191, K_cos_sim_to_full=1.0000
strength=1.00: concept_attn_mass=0.1755, K_cos_sim_to_full=1.0000
```

**Verdict:** K direction is identical at all strengths (cosine sim = 1.0), confirming the root cause. Attention mass barely varies. Binary confirmed.

---

## Recommendation: Implementation Priority

| # | Strategy | Verified | Linearity | Cost | Complexity | Priority |
|---|----------|:--------:|-----------|------|------------|:--------:|
| 2 | Post-Softmax Gating | ✅ | Best | 1x | Medium | **1st** |
| 1 | Pre-Softmax Logit Bias | ✅ | Good (tune beta) | 1x | Medium | **2nd** |
| 3 | Timestep Scheduling | — | Untested | 1x | Low | **3rd** |
| 5 | Dual Cross-Attention | ⚠️ | Needs normalization | ~1.5x | Medium | 4th |
| 6 | CFG Decomposition | — | Certain | 2-3x | High | 5th |
| 4 | Noise Corruption | ❌ | Broken (rework needed) | 1x | Low | Shelved |

**Recommended first experiment: Strategy 2 (Post-Softmax Gating)** because:
1. Numerically verified: near-perfect linear response
2. Operates at 1x compute cost
3. No tunable parameters — strength maps directly to attention mass fraction
4. The gating+renormalization math is trivial to implement and debug

**Recommended second experiment: Strategy 1 (Pre-Softmax Logit Bias)** because:
1. Also numerically verified as smooth
2. Provides a different response curve (more compressed, exponential feel) that may be artistically useful as an alternative
3. Tune beta parameter: try 5, 7, 10 and evaluate visually

**Quick validation: Strategy 3 (Timestep Scheduling)** can be tested immediately with zero implementation risk — it's just conditioning logic, no model patching. Good for confirming that "concept for N% of steps" produces proportional influence.

**Important: both Strategy 1 and 2 require `set_model_attn2_replace()`** (full attention replacement). Before implementing, verify this API works on your target architecture (Qwen-Image MMDiT). If it doesn't, Strategy 3 (timestep scheduling) becomes the primary approach since it requires no attention hooks.

---

## Immediate Debugging: V-Only Patch Verification

Before implementing new strategies, verify the V-Only patch is actually executing:

```python
def make_v_only_attn_patch(num_concept, strength):
    call_count = [0]

    def patch(q, k, v, extra_options):
        call_count[0] += 1
        if call_count[0] <= 3:  # Log first 3 calls
            print(f"[Kinamix V-Only] PATCH CALLED #{call_count[0]}: "
                  f"q={list(q.shape)}, k={list(k.shape)}, v={list(v.shape)}, "
                  f"strength={strength}")

        k = k.clone()
        v = v.clone()
        k[:, -num_concept:, :] = 0
        v[:, -num_concept:, :] *= strength
        return (q, k, v)

    return patch
```

If the patch is never called, the issue is architectural — `set_model_attn2_patch` may not hook into MMDiT's attention blocks. In that case, investigate `set_model_patch()` or architecture-specific patch methods for Qwen-Image/Flux.

---

## Glamin-Inspired: Corridor Mapping

From Glamin's geometry diffing pattern, we can apply the concept of **boundary probes** to empirically map the strength corridor for any new strategy:

1. Generate images at strengths [0.0, 0.05, 0.10, ..., 1.0]
2. Compute CLIP similarity between each image and the concept reference
3. Plot CLIP similarity vs. strength — a monotonically increasing, smooth curve indicates success
4. Compute the "corridor width" as the strength range over which CLIP similarity transitions from baseline to maximum (currently ~0 for all methods)

Target: corridor width > 0.5 (meaning the transition from no-concept to full-concept spans at least half the 0-1 range).

---

## References

- arXiv:2603.17998 — "The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous Image Steering"
- arXiv:2505.12677 — CURE: Concept Unlearning via Orthogonal Representation Editing
- arXiv:2308.06721 — IP-Adapter: Text Compatible Image Prompt Adapter
- arXiv:2501.19399 — Scalable-Softmax Is Superior for Attention (logit bias analysis)
- arXiv:2509.18831 — Text Slider: Efficient Continuous Concept Control via LoRA
- arXiv:2511.00103 — FreeSliders: Training-Free Concept Sliders
- Google Prompt-to-Prompt — AttentionReweight equalizer pattern
- Gandikota et al. (ECCV 2024) — Concept Sliders: LoRA Adaptors for Precise Control
