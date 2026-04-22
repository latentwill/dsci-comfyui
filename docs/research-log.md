# DSCI Strength Scaling — Research Log

**Project:** kinamix-embeddings-comfyui
**Started:** 2026-04-03
**Last Updated:** 2026-04-22
**Status:** Noise Corruption remains the best inference-only strength mechanism (2026-04-05). Exp 30 ran 2026-04-22: the 3-pass CFG-Tri infrastructure is validated end-to-end on MMDiT — sampler hook fires, math is correct — but `concept_scale` is phase-discontinuous on the current α=1-trained embeddings, as theory predicts. The next meaningful move on smoothness is the Exp 33 retrain (angular stability + CFG invariance), which is specifically designed to make `d` a canonical direction against which `α·d` scales linearly.

---

## The Problem

DSCI concept tokens (4-5 tokens, norm ~3.1, dim 3584) dominate the transformer's softmax attention at any non-zero magnitude. Naive strength scaling is binary: fully on or fully off.

**Root cause:** Softmax attention responds to angular similarity (direction), not magnitude. The attention weight for token j is:

```
attention_weight_j = exp(q . k_j / sqrt(d)) / sum_i exp(q . k_i / sqrt(d))
```

This is a competition — tokens compete for attention mass based on angular similarity to the query. The denominator normalizes everything, so absolute magnitude cancels out. DSCI concept tokens point in a fundamentally different direction from text tokens (angular distance likely 60-90 degrees). Any token that points in the concept direction wins a fixed share of attention, regardless of its magnitude.

**Architecture constraint:** Qwen-Image (Flux 2 Klein) uses MMDiT with joint attention (attn1 only) — no cross-attention (attn2). This means `set_model_attn2_patch()` and `set_model_attn2_replace()` are no-ops. All model patches must target attn1.

**Conditioning structure:** Qwen-Image ComfyUI conditioning is `[1, seq_len, 3584]` (float32, CPU) with `pooled_output` metadata only — no attention mask. ComfyUI builds the attention mask internally from sequence length.

---

## Experiment Log

### Experiment 1: DFG Linear Interpolation

| | |
|---|---|
| **Date** | 2026-04-03 |
| **Method** | Interpolate between text-only and text+concept conditioning: `output = text_only + s * (text_plus_concept - text_only)` |
| **Where** | Conditioning space (pre-KSampler) |
| **Result** | FAILED — binary above 0.06 |
| **Why** | In concept positions, text_only is zero-padded. So: `interpolated = 0*(1-s) + concept*s = concept*s`. This is pure magnitude scaling. Cosine similarity between `concept*s` and `concept` is 1.0 for any s > 0. Softmax doesn't care about magnitude, only direction. |
| **Evidence** | strength=0.4 vs strength=1.0: `scaled_norm` changes (1.31 vs 3.10) but images nearly identical. K direction identical at all strengths (cosine sim = 1.0). Attention mass barely varies (0.25 at s=0.25 vs 0.18 at s=1.0). |
| **Sweet spot** | 0.01-0.05 (compressed). 0.01 = subtle, 0.03 = moderate (default), 0.05 = strong, 0.06+ = full takeover. |
| **Decision** | KEEP as fallback — works for coarse control. |

### Experiment 2: SLERP Spherical Interpolation

| | |
|---|---|
| **Date** | 2026-04-03 |
| **Method** | Interpolate along hypersphere between text and concept conditioning vectors, preserving norm while rotating direction. |
| **Where** | Conditioning space (pre-KSampler) |
| **Result** | FAILED — binary at 0.25 |
| **Why** | The angle between text-mean and concept tokens is ~60-90 degrees. SLERP at t=0.25 rotates 15-22 degrees toward the concept direction. Softmax has a sharp sigmoid-like response to angular differences — once past ~10-15 degrees of rotation toward a distinctive direction, softmax locks on. The transition zone is extremely narrow relative to the full 0-90 degree range. |
| **Evidence** | strength=0.25 produced images nearly identical to strength=1.0. |
| **Decision** | REMOVED from codebase. |
| **Refs** | arXiv:2603.17998 ("The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous Image Steering") |

### Experiment 3: Orthogonal Projection Decomposition

| | |
|---|---|
| **Date** | 2026-04-03 |
| **Method** | Decompose concept embedding into parallel (shared with text) and perpendicular (concept-unique) components. Scale only perpendicular: `output = text + s * perp`. |
| **Where** | Conditioning space (pre-KSampler) |
| **Result** | FAILED — even strength=0 showed concept applied |
| **Why** | The perpendicular component IS the concept's directional identity — what makes it different from text. Even a small perpendicular component creates enough angular deviation for softmax to capture. Scaling the perpendicular component still preserves enough directional signal for softmax to lock on. |
| **Evidence** | Binary behavior at all tested strengths. strength=0 should have been pure text but still showed concept influence. |
| **Decision** | REMOVED from codebase. |
| **Refs** | CURE (arXiv:2505.12677), SteerDiff (arXiv:2410.02710) |

### Experiment 4: V-Only K-Zero + V-Scale

| | |
|---|---|
| **Date** | 2026-04-03 |
| **Method** | Zero concept K vectors (`k[:, -num_concept:, :] = 0`) so softmax ignores them, then scale V vectors: `v[:, -num_concept:, :] *= strength`. Concept influences output only through V (post-softmax linear operation). |
| **Where** | Model patch — initially attn2_patch, migrated to attn1_patch |
| **Result** | PARTIAL — patch didn't fire on Qwen-Image (no attn2 on MMDiT) |
| **Why (initial failure)** | `set_model_attn2_patch` registered on blocks but never fired because Qwen-Image MMDiT uses joint attention (attn1 only), not cross-attention (attn2). Zero K vectors also don't make concept tokens invisible — they produce `q . 0 = 0`, giving `exp(0)/Z` attention weight, which is non-trivial (10-20% of total attention with 5 concept tokens out of 20). |
| **Why (after fix)** | After migrating to attn1_patch with 4D tensor indexing, clear strength differentiation visible. V-scaling post-softmax is genuinely linear. |
| **Decision** | KEEP — attn1 version works. Needs further testing for full 0-1 range linearity. |

### Experiment 5: Post-Softmax Gating on attn2

| | |
|---|---|
| **Date** | 2026-04-04 |
| **Method** | Replace attention computation via `set_model_attn2_replace()`. After softmax computes attention weights, multiply concept token weights by strength, renormalize. Directly controls attention mass fraction to concept tokens. |
| **Where** | Model patch — attn2_replace |
| **Result** | FAILED — no-op on MMDiT |
| **Why** | Registered on 60 blocks but never fired. Output identical to linear interpolation. Same architectural issue as V-Only initial attempt: Qwen-Image MMDiT has no attn2, only attn1. The math is verified correct (numerically confirmed near-perfect linear response in simulation), but the hook target was wrong. |
| **Evidence** | Simulation results confirmed best linearity of all strategies: s=0.25 -> attn_mass=0.0505, s=0.50 -> 0.0962, s=0.75 -> 0.1376, s=1.00 -> 0.1755. Nearly perfectly proportional. But actual generation showed no effect. |
| **Decision** | REMOVED attn2 version. Needs migration to attn1 (same fix as V-Only). |

### Experiment 6: CFG as Concept Strength

| | |
|---|---|
| **Date** | 2026-04-04 (observation) |
| **Method** | Standard classifier-free guidance. CFG operates on model output deltas in noise/velocity space: `v_final = v_uncond + cfg * (v_cond - v_uncond)`. |
| **Where** | Sampler level (denoiser output space) |
| **Result** | WORKS — only control that produced visible strength differentiation |
| **Why** | CFG operates post-attention on model output deltas. It never encounters the softmax competition problem because it works in noise space where scaling is genuinely linear. The concept's contribution enters through the difference `v_cond - v_uncond`, and `cfg` scales that difference proportionally. |
| **Decision** | Lean into this with dedicated nodes. CFG decomposition (`v_uncond + cfg_text * (v_text - v_uncond) + cfg_concept * (v_concept - v_text)`) is the principled extension — 3 passes but provably linear. |

---

## Key Insights

1. **Conditioning-space methods are fundamentally binary for DSCI embeddings.** All reduce to magnitude scaling in concept positions because text_only uses zero-padding. Cosine similarity to full = 1.0 at any scale factor. Softmax only responds to direction.

2. **attn2 hooks are no-ops on MMDiT architectures.** Qwen-Image (Flux 2 Klein) uses joint attention (attn1). Cross-attention (attn2) blocks exist but never fire during inference. Any model patch strategy must target attn1.

3. **Post-softmax operations work.** Both V-Only V-scaling and CFG scaling operate after the softmax competition has resolved. V is linearly combined post-softmax. CFG operates on denoiser outputs. Both bypass the angular-similarity lock-on.

4. **CFG is the proven path.** It operates at the denoiser level where scaling is genuinely linear. The cost is additional forward passes (2x-3x), but it's architecture-agnostic and provably correct.

---

## V2 Experiment Results (2026-04-04)

### Experiment 7: Timestep Scheduling

| | |
|---|---|
| **Date** | 2026-04-04 |
| **Method** | Concept tokens active for a scheduled portion of denoising steps. Tried start-first, then end-first (concept in final N% of steps). |
| **Where** | Conditioning metadata (ComfyUI start_percent/end_percent) |
| **Result** | **FAILED — fundamental limitation** |
| **V1 (start-first)** | Green squares — single conditioning entry, no text guidance outside window. |
| **V2 (multi-entry)** | Fixed green squares, but 50-75% identical to 100% — early steps commit composition. |
| **V3 (end-first)** | 0% correct. 25% barely visible (~5%). 50% showing but weak (~15-25%). 75% incoherent (giant face, green tint). 100% proper full embedding. |
| **Why V3 fails** | Hard binary transition mid-denoise. At 75%, concept appears at step 25% — early enough to affect structure but late enough that text composition already committed. Model tries to reconcile two conflicting compositions → incoherence. Works for subtle texture (25-50%) but can't produce smooth 0-100% gradation. |
| **Decision** | REMOVED from codebase. Timestep scheduling is fundamentally limited for concept strength control — the binary on/off per-step creates irreconcilable mid-denoise discontinuities. |
| **Node structure** | `KinamixTimestepSchedule` node: single strength slider (0-1), called `apply_timestep_schedule()` in scaling.py. Generated multiple conditioning entries: text+concept (active during scheduled window) + text-only (active outside). |

### Experiment 8: Noise Corruption

| | |
|---|---|
| **Date** | 2026-04-04 |
| **Method** | Corrupt concept tokens with norm-matched Gaussian noise. `corrupted = strength * tokens + (1-strength) * noise`. Noise destroys directional coherence that softmax locks onto. |
| **Where** | Conditioning space (pre-KSampler) |
| **Result** | **MOST PROMISING** — first strategy to show genuine sub-full-strength differentiation |
| **Evidence** | 25% strength ≈ 40% visual effect (closest to linear yet). Visible, meaningful gradient between strengths. |
| **Issue** | strength=0.0 produced random noise tokens instead of no-embedding output. The noise was independent Gaussian, not related to the generation seed. |
| **Fix** | strength < 1e-6 now skips concept tokens entirely → identical to no-embedding generation. |
| **Why it works** | Noise corruption DESTROYS the angular signature that softmax competes on. At low strength, the noise-dominated direction is random — softmax can't consistently attend to it. At high strength, the concept direction dominates. Unlike magnitude scaling (where direction is always preserved), this genuinely degrades the directional signal. |
| **Status** | FIXED — **best candidate for primary strength control** |

### Experiment 9: Concept CFG

| | |
|---|---|
| **Date** | 2026-04-04 |
| **Method** | Override KSampler cfg_function with concept_cfg scaling: `uncond + concept_cfg * (cond - uncond)`. |
| **Where** | Sampler CFG function (denoiser output space) |
| **Result** | **FAILED — fundamentally broken** |
| **Evidence** | concept_cfg=0 produced Gaussian noise (raw uncond output, no guidance). All other values produced green/brown squares. |
| **Why** | `set_model_sampler_cfg_function` replaces the ENTIRE CFG mechanism. There's no way to separate text guidance from concept guidance — the callback only receives cond_denoised and uncond_denoised. At concept_cfg=0: `output = uncond` = no guidance at all. At any value: it's rescaling global guidance, not concept-specifically. Would need ComfyUI to expose a 3-way callback (cond, uncond, text-only baseline) which it doesn't. |
| **Decision** | REMOVED from codebase. Unfixable without upstream ComfyUI changes. |

### Experiment 10: Latent Blend

| | |
|---|---|
| **Date** | 2026-04-04 |
| **Method** | Two KSampler passes (with/without concept), blend latents: `output = (1-s) * base + s * concept`. |
| **Where** | Post-generation latent space |
| **Result** | FAILED — pixel-space crossfade of two binary outputs |
| **Why** | This is just alpha blending two completed images in latent space. It doesn't produce "partial concept influence" — it produces a ghostly overlay of two fully-committed images. Not useful for strength control. |
| **Decision** | REMOVED from codebase. |

### Experiment 11: Gated attn1 (K-scaling)

| | |
|---|---|
| **Date** | 2026-04-04 |
| **Method** | Scale concept K vectors in joint attention: `k[:, -num_concept:, :] *= strength`. Reduces concept's competitive advantage in softmax by shrinking dot products. |
| **Where** | Model patch — attn1_patch |
| **Result** | FAILED — mostly binary with one anomalous output |
| **Evidence** | 25% produced a novel output with strong signal. Every other value (0%, 50%, 75%, 100%) produced the same full-strength embedding image. |
| **Why** | Same root cause as V-Only Experiment 4: zeroing K doesn't eliminate attention. `q · 0 = 0 → exp(0)/Z ≈ 1/seq_len` per concept token. With 5 concept tokens out of ~37 total, that's ~13% baseline attention to concept positions. Since V vectors remain at full strength, even this uniform attention is enough for high-norm concept V vectors to dominate the output. The 25% anomaly likely hits a narrow interference regime where scaled K vectors partially disrupt text attention patterns without fully dominating, producing a qualitatively different (but not "less concept") result. |
| **Decision** | K-scaling alone insufficient. Would need paired V-scaling to truly control concept contribution. |

### Noise Corruption — iterative improvements

| | |
|---|---|
| **Date** | 2026-04-04 |
| **Iteration 1** | Added power curve `effective = strength^curve`. curve=2.0 still compressed — 75% slider = 56% concept (locked on). Bumped default to curve=3.0. |
| **Iteration 2** | curve=3.0 test: 25% slider (effective 1.6%) produced wildly different random imagery (south american woman) instead of subtle concept. 50% slider matched old 25% (moderate). 75-100% nearly identical. |
| **Root cause** | Noise tokens at full norm = "random concept." Softmax attends to random noise tokens just as hard as concept tokens. Direction corruption alone isn't enough. |
| **Iteration 3** | Added `corrupted *= effective` (magnitude suppression). Dual mechanism: direction + magnitude. |
| **Iteration 3 test** | 25-50% = simplistic brightly colored drawings (not subtle concept — random noise interference at reduced-but-visible magnitude). **75% = gorgeous, halfway between embedding and baseline** (the sweet spot). 100% = full embedding. |
| **Analysis** | Sweet spot at effective ~0.42. Below effective ~0.15, noise-dominated tokens at any visible magnitude create colorful interference. The "useful range" is effective 0.15-1.0. |
| **Iteration 4** | curve=1.25 (puts sweet spot at slider 50%). Added noise floor=0.15 — below this effective, skip tokens entirely (baseline, no colorful interference). Slider 0-~20% = baseline, 25% = just above floor (subtle), 50% = sweet spot, 75% = strong, 100% = full. |
| **Iteration 4 test** | 25-50% still produced brightly colored simplistic drawings despite magnitude suppression + noise floor. 75% = gorgeous half-strength (same sweet spot). Magnitude suppression insufficient to eliminate noise interference at low-mid range. |
| **Iteration 5: Text-mean interpolation** | Replaced Gaussian noise with text conditioning mean as interpolation target. Theory: at low strength tokens point in text-mean direction → softmax ignores them (invisible). At high strength, direction rotates toward concept. Unlike DFG (which interpolated from ZERO, preserving cosine sim = 1.0), text-mean interpolation changes DIRECTION. |
| **Iteration 5 test** | **FAILED — binary**, same as DFG Experiment 1. Barely any change from 0 to ~90%, then sudden full embedding lock-on. Softmax treats text-like tokens as text regardless of angular deviation. The ~6-30° rotation is not enough — softmax has very sharp angular discrimination for concept vs text. |
| **Key insight** | Two approaches, opposite failure modes. Noise = genuine gradient but low-end interference. Text-mean = clean baseline but no gradient. Need BOTH: text-mean for clean endpoints, noise for mid-range novelty. |
| **Iteration 6: Hybrid text-mean + noise bump** | `base = (1-s)*text_mean + s*concept` (direction), `noise_bump = 4*s*(1-s)*noise` (peaks at s=0.5, vanishes at endpoints). `token = base + noise_bump`. At s=0: text-mean, no noise → baseline. At s=0.5: half concept + max noise → novel, attracts softmax. At s=1.0: pure concept, no noise → clean. |
| **Iteration 6 test** | **FAILED** — same binary behavior as text-mean alone. The noise bump wasn't enough to break softmax lock-on at mid-range. Conditioning-space-only approaches exhausted for smooth gradation. |

### Experiment 12: Dual KV Scaling on attn1 (2026-04-04)

| | |
|---|---|
| **Date** | 2026-04-04 |
| **Method** | Scale BOTH K and V vectors for concept tokens by strength in attn1: `k_concept *= s`, `v_concept *= s`. Double suppression. |
| **Where** | Model patch — attn1_patch (joint attention, MMDiT compatible) |
| **Mechanism** | Concept contribution ≈ s × f(s) where f(s) is softmax response. At s=0, both K=0 and V=0 guarantee exactly zero concept contribution — unlike K-only (Exp 11) which left ~13% residual via uniform attention on full-strength V vectors. |
| **Expected curve** | s² compression at low end (0-0.25 may compress to near-baseline). Linear response near s=1. |
| **Risk** | Low-end compression. Potential fix: power curve `effective = s^(1/curve)` to expand low end. |
| **Status** | **FAILED — removed from codebase** |
| **Notes** | Never produced meaningful strength differentiation in testing. Removed along with nodes and scaling functions. |

### Experiment 13: Output DFG via Multi-Conditioning (2026-04-04)

| | |
|---|---|
| **Date** | 2026-04-04 |
| **Method** | Two conditioning entries — text+concept (weight=s) and text-only (weight=1-s) — blended by ComfyUI's `calc_cond_batch` at denoiser level. |
| **Where** | Conditioning manipulation (no model patch) |
| **Mechanism** | `ε_blended = s * ε_concept + (1-s) * ε_text`, then standard CFG. Concept contribution = `cfg * s * (ε_concept - ε_text)` — perfectly linear in s. No softmax anywhere in the scaling path. |
| **Cost** | 50% compute increase (3 model passes per step vs 2) |
| **Risk** | Depends on ComfyUI's `calc_cond_batch` behavior with different-length conditioning entries. Metadata `"strength"` key may not behave as expected in all sampler implementations. |
| **Status** | **FAILED — removed from codebase** |
| **Result** | Incoherent images — loses image structure at intermediate strengths |
| **Why it fails** | Multi-conditioning produces two separate model passes with different compositions (concept vs text-only). Linearly blending noise predictions from two competing compositions creates incoherent results — same failure mode as Latent Blend (Exp 10) but in noise space. Mathematically linear ≠ perceptually smooth. The model commits to different structures in each pass, and averaging those predictions produces muddy, incoherent images. |

### Experiment 14: Corridor-Gated KV (2026-04-04)

| | |
|---|---|
| **Date** | 2026-04-04 |
| **Method** | Per-token K+V gating where each concept token's gate is based on cosine distance from text-mean (distinctiveness). |
| **Where** | Model patch — attn1_patch (joint attention, MMDiT compatible) |
| **Mechanism** | Most distinctive tokens (color grading, film grain) activate first; generic tokens (scene composition) only at high strength. Gate = sigmoid((dist_normalized - (1-s)) / temperature) × s. Creates natural feature priority ordering. |
| **Parameters** | temperature=0.15 (sigmoid sharpness), strength controls corridor width |
| **Risk** | With only 5 tokens, threshold computation is coarse. Most distinctive ≠ most perceptually important (depends on DSCI training distribution). |
| **Status** | **FAILED — never produced meaningful strength differentiation** |
| **Nodes** | Kinamix Corridor KV Apply + Kinamix Corridor KV Patch (kept in codebase for reference) |

### Experiment 15: Output DFG + Noise Corruption (2026-04-05)

| | |
|---|---|
| **Date** | 2026-04-05 |
| **Method** | Combine Output DFG multi-conditioning with noise corruption of concept tokens. Single strength slider drives both corruption amount and output blend weight. |
| **Where** | Conditioning manipulation (no model patch) |
| **Mechanism** | Entry A: text + noise_corrupt(concept, s), weight = s. Entry B: text only, weight = 1-s. Double suppression: at low s, corrupted tokens produce weak signal AND have low blend weight. |
| **Why** | Standalone noise corruption (Exp 8) has colorful bleed at low-mid strength — noise tokens at visible magnitude create random color artifacts. Pure Output DFG (Exp 13) linearly crossfades two binary outputs. Combining them: noise corruption degrades the angular signature within Entry A, while Output DFG blend weight suppresses Entry A's contribution at low strength. Even if corrupted tokens produce colorful artifacts in Entry A's model pass, the low blend weight (e.g., 10% at s=0.1) suppresses them against 90% pure text. |
| **No power curve or noise floor** | Unlike standalone noise corruption, no band-aids needed — the Output DFG blend weight handles low-end suppression naturally. |
| **Cost** | ~50% compute increase (3 model passes per step vs 2) |
| **Status** | **FAILED — removed from codebase** |
| **Result** | Same incoherence as Output DFG (Exp 13) — multi-conditioning blending is the root cause |
| **Why** | Adding noise corruption to Entry A doesn't fix the fundamental problem: two model passes produce competing compositions that blend incoherently. The double suppression worked in theory but the multi-conditioning mechanism itself is broken for this use case. |

### Experiment 16: Scale Parameter — Confirmed No-Op (2026-04-05)

| | |
|---|---|
| **Date** | 2026-04-05 |
| **Method** | Test `scale` parameter (magnitude multiplier) in isolation: scale=1 vs scale=2 at fixed strength values (0.75, 1.0). |
| **Where** | Conditioning space — `corrupted *= scale` after noise corruption + magnitude suppression |
| **Result** | **CONFIRMED NO-OP — scale has zero visible effect** |
| **Evidence** | scale=1 and scale=2 produce identical images at strength=0.75 and strength=1.0. No visible difference at any strength. |
| **Why** | Same root cause as Experiments 1-3. Scale only changes magnitude. Softmax computes attention from angular similarity (direction), not magnitude. At strength=0.75 (effective≈0.69), the surviving concept direction is strong enough for softmax to lock on regardless of magnitude. Doubling magnitude doubles the numerator in softmax, but the denominator grows proportionally — the attention share barely moves. |
| **Key insight** | The only mechanism that produces smooth gradation is **directional corruption** (noise blending). ALL magnitude-only operations are fundamentally binary due to softmax saturation: DFG interpolation (Exp 1), SLERP (Exp 2), Orthogonal (Exp 3), and now scale (Exp 16). |
| **Decision** | REMOVED `scale` parameter from Apply Embedding Qwen node and `apply_noise_corrupt`. |

### Experiment 17: Token Repetition for Long Prompts (2026-04-05)

| | |
|---|---|
| **Date** | 2026-04-05 |
| **Method** | Duplicate concept tokens proportional to text length: `repeats = round(text_len / 15)`. At 100 text tokens: 5 concept → 35 tokens (~26% share, back in training regime). Each repeated token gets independent noise corruption. |
| **Where** | Conditioning space — token duplication before noise corruption |
| **Result** | **PARTIAL — concept style returns but quality degrades** |
| **Evidence** | Embedding effect clearly visible again with long prompts. But repeated tokens cause loss of detail and artistic coherence — "field of flowers becomes yellow texture." Concept influence present but aesthetically unacceptable at high repeat counts (7x). |
| **Why it degrades** | 35 identical-direction tokens at the end of the sequence create a block that overwhelms the compositional information. The model sees "concept concept concept..." repeated, which collapses fine detail into flat texture. The concept influence is restored but at the cost of the nuanced text information. |
| **Decision** | KEEP as experimental option (`token_repeat`). Confirms the problem IS attention share (not direction), but brute-force repetition is too coarse. |

### Experiment 18: Scale on Long Prompts (2026-04-05)

| | |
|---|---|
| **Date** | 2026-04-05 |
| **Method** | Re-test scale parameter specifically with long prompts (100+ text tokens) at higher values (scale=3-5). Theory: in the drowning regime (~5% concept attention), exp() amplification might overcome the large denominator. |
| **Where** | Conditioning space — `corrupted *= scale` after noise corruption |
| **Result** | **FAILED — still no visible effect even on long prompts** |
| **Evidence** | scale=1 vs scale=3-5 with sunflower prompt — identical images. |
| **Why** | Even in the drowning regime, the concept's directional advantage already maximizes its per-token attention weight. The problem isn't per-token weight — it's token COUNT. 5 tokens each getting their maximum attention weight still sums to ~5% total share against 100 text tokens. Scale amplifies per-token weight, but the aggregate attention mass remains proportional to count. |
| **Key insight** | Long-prompt drowning is a COUNT problem, not a WEIGHT problem. The only solutions that work must either increase concept count (repetition) or spread concept into existing tokens (tinting). |
| **Decision** | REMOVE scale again. Confirmed dead for ALL prompt lengths. |

---

## V3 Long-Prompt Compensation Strategies (2026-04-05)

### The Problem

Concept tokens (4-5 tokens) lose softmax attention share against long prompts (100+ text tokens). Strength control works perfectly for short prompts (~15 text tokens, 25% concept share). Long prompts drop concept to ~5% share — embedding has no visible effect.

**Root cause:** Token COUNT, not direction or magnitude. 5 tokens can't win against 100 regardless of how loud or directionally distinct they are.

**Constraint:** Noise corruption curve (strength, curve, noise floor) is locked in and must not be modified. Any long-prompt solution must work ON TOP of the existing strength mechanism.

### Strategy A: Concept Tinting (Exp 19)

**Hypothesis:** Instead of appending concept tokens and competing in softmax, rotate every text token's direction slightly toward the concept. Each text token becomes a concept carrier. Longer prompts = MORE carriers, not fewer. The count problem inverts.

**Method:**
```
concept_dir = normalize(mean(concept_tokens))
for each text_token:
    tinted = text_token + tint_strength * concept_dir * text_token.norm()
    tinted = tinted * (text_token.norm() / tinted.norm())  # preserve magnitude
```

**Why it might work:** Bypasses softmax competition entirely — concept information lives IN the text tokens, not alongside them. Direction rotation is the only mechanism proven to affect attention (Exp 8). At low tint_strength, text information is preserved; at high tint_strength, all tokens point toward concept.

**Risk:** DSCI embeddings were trained as appended tokens, not as a direction to rotate into. The learned concept representation may not transfer to a "tinting" application. Text coherence may degrade if tokens are over-rotated.

**Result:** Has a real effect — visually distinct from baseline. But brings in "weight decay zero concepts" rather than actual style. The concept MEAN direction averages out the distinctive per-token features (color grading, film grain, etc.) into a generic concept signal. Artistically interesting but not the intended concept transfer.

**Key insight:** Mean-based tinting loses per-token specificity. The 4-5 concept tokens each encode different aspects. Averaging them destroys this structure. Need per-token proximity-based tinting instead.

### Strategy A-2: Proximity Tinting (Exp 19b)

**Hypothesis:** Instead of tinting all text tokens with the concept MEAN, tint each text token with its nearest concept token based on cosine similarity. Text tokens that are already angularly close to a concept token get tinted with THAT specific concept token. Distant text tokens are left untouched.

**Method:**
```
for each text_token:
    sims = cosine_similarity(text_token, each concept_token)  # [num_concept]
    nearest_idx = argmax(sims)
    nearest_sim = sims[nearest_idx]
    gate = max(0, (nearest_sim - threshold) / temperature)  # proximity gate
    tinted = text_token + gate * tint_strength * concept_tokens[nearest_idx] * text_token.norm()
    tinted = tinted * (text_token.norm() / tinted.norm())
```

**Why it should improve over A:** Each concept token influences only its angular neighborhood. "golden hour warm light" text tokens that are close to the color-grading concept token get tinted with color grading specifically, not with the average. "woman standing" tokens that are far from all concept tokens stay untouched. Preserves text coherence while injecting concept features where they're contextually relevant.

**Connection to Corridor KV (Exp 14):** Same proximity-gating principle but applied to text tokens in conditioning space rather than to concept K/V in attention. The "corridor" is the angular neighborhood around each concept token.

### Strategy B: Attention Bias Injection (Exp 20)

**Hypothesis:** Add a constant bias to attention logits for concept token positions before softmax. Directly boosts concept attention weight independent of token count or magnitude.

**Method:** attn1 model patch:
```
attn_logits[:, :, :, concept_positions] += bias  # before softmax
```

**Why it might work:** Proven technique (ALiBi, relative position encodings). Directly controls attention allocation post-dot-product, pre-softmax. The bias is additive inside exp(), so it multiplicatively scales attention weight. A bias of +2.0 roughly 7x concept attention weight per token.

**Risk:** attn1 is joint image+text attention. Boosting concept attention must not disrupt image self-attention. Requires understanding MMDiT's attention tensor shapes. More invasive than conditioning-space methods.

### Strategy C: Adaptive Repeat (Exp 21)

**Hypothesis:** Token repetition capped at 2-3x max. Lower repeat counts may preserve quality while still meaningfully increasing concept attention share.

**Method:** `repeats = min(3, max(1, round(text_len / ref_text_len)))`. At 100 text tokens: 5 → 15 tokens (~13% share vs 5% without). Half the training-regime share, but 2.5x better than no repetition.

**Why it might work:** Token repetition confirmed to restore concept presence (Exp 17). The quality degradation may be proportional to repeat count. 3x is much less disruptive than 7x while still tripling concept mass.

**Risk:** May not be enough — 13% share might still be below the perceptual threshold for concept visibility. Quality degradation may start even at 2x.

### Strategy D: Proximity Activation Steering (Exp 22)

**Hypothesis:** Add concept direction as a residual to the attention OUTPUT at every transformer block, but only for tokens that are angularly close to concept tokens in the model's internal representation space. This is proximity tinting operating inside the model instead of on raw conditioning.

**Method:** attn1 output patch via `set_model_attn1_output_patch`:
```
For each token in attention output:
    sims = cosine_similarity(token, each concept_token)
    nearest_sim, nearest_idx = max(sims)
    gate = sigmoid((nearest_sim - 0.1) / 0.1)
    token += gate * strength * nearest_concept_dir * token_norm
```

**Why it's fundamentally different from previous model patches:**
- Exp 4/5/11/12/14 manipulated attention INPUTS (K, V) — fighting softmax
- This operates on attention OUTPUT — after softmax has already computed
- Previous patches tried to control attention weights; this adds a residual independently
- Proximity gating means only nearby tokens are affected (not uniform like mean tinting)
- Each concept token influences its own neighborhood in the model's evolving representation space

**Why it should work for long prompts:**
- Operates on ALL tokens (image latents + text), not just text conditioning
- Image latent tokens (~4096 at 1024x1024) are the majority — and they're what becomes the image
- Independent of text token count — concept influence comes from proximity in hidden state space, not from competing in softmax
- At each transformer block, representations evolve — what's "nearby" changes per layer

**Architecture:** Two-node pattern (Apply + Patch):
- `KinamixActivationSteeringApply`: stores concept tokens + strength in conditioning metadata
- `KinamixActivationSteeringPatch`: takes MODEL + CONDITIONING, registers attn1_output_patch

**Parameters:** strength (0-1, default 0.1, step 0.01). Very fine-grained — this is a new intervention point with unknown sensitivity.

**Risk:** Concept tokens are trained in 3584-dim conditioning space. The model's inner dim may differ (e.g., 3072). Dim mismatch handled by truncation/padding but the concept direction may not transfer cleanly to the model's representation space.

**Result:** **FAILED — patch never fires on MMDiT.** `set_model_attn1_output_patch` registers but the callback is never executed. Same architectural dead end as attn2 patches (Exp 5). Node execute fires ("Patching attn1 output" logged), 0 patches attached to model, zero "PATCH FIRED" logs. All concept effect in test images came from Apply Embedding Qwen noise corruption, not from steering.

**Key insight:** ALL model patching methods are unreliable on Qwen-Image MMDiT:
- `set_model_attn2_patch` — no-op (Exp 4, 5)
- `set_model_attn2_replace` — no-op (Exp 5)
- `set_model_attn1_patch` — fires but K/V manipulation is binary (Exp 11, 12, 14)
- `set_model_attn1_output_patch` — no-op (Exp 22)

**Conclusion:** Conditioning-space methods are the ONLY reliable intervention point for Qwen-Image. Proximity tinting in conditioning space (Strategy A-2) remains the most promising approach for long-prompt compensation.

---

## Basin Phase Transition Discovery (2026-04-05)

### Observation

Mean-based concept tinting (Exp 19) revealed a **phase transition** between tint=0.5 and tint=0.7:
- **tint 0.0-0.5:** Gradual compositional changes. Text tokens remain in the text-interpretable region of representation space. Concept influence is subtle — generic "weight decay" look.
- **tint 0.7:** Sudden shift to strong blue coloring with fundamentally different artistic results. Matches appearance of ~10k training step checkpoints (early/undertrained embeddings).
- **tint 0.7+:** Deep in the concept's low-frequency basin.

### Theory: Language Basin Boundary Crossing

The phase transition is the text tokens crossing a **basin boundary** in the model's representation space. Below the threshold, tokens are "text with concept flavor." Above, they've entered the concept's low-frequency basin — the same region concept tokens occupy at ~10k training steps.

**Why it matches early training:** The concept MEAN direction encodes only low-frequency features (dominant color, overall tone) because:
1. The 4-5 final concept tokens each specialize in different aspects (color, texture, grain, composition)
2. Their mean averages out all per-token specificity
3. Low-frequency features (color) are what all tokens share — high-frequency features (texture, style) are encoded in per-token deviations from mean
4. Neural networks learn low-freq first (~10k steps) → high-freq later (convergence)
5. Therefore: concept mean ≈ ~10k step checkpoint in representation space

### Ablation Results (2026-04-05)

| Test | Variable | Result |
|---|---|---|
| Fine-grained sweep (0.50-0.70) | Tint value | Sharp transition confirmed — not gradual |
| Same sweep, different seeds | Seed stability | **STABLE — same threshold across seeds.** Confirms true basin boundary, not compositional artifact. |
| Same sweep, short vs long prompts | Prompt length | **DIFFERENT threshold.** Short prompts cross basin at lower tint (fewer tokens = less text mass resisting rotation). Long prompts need higher tint. Basin location is fixed; force needed to reach it scales with token count. |
| Same sweep, different concept embeddings | Concept identity | NOT TESTED — only one embedding available. Training more concepts tonight. |

**Above-basin behavior:** At tint>0.7, prompt content disappears (no sunflowers, no lady with hat). Model generates from concept direction alone without text anchors — produces scifi-adjacent aesthetic. This is the concept's "default scene" when freed from prompt constraints. The model decodes whatever the concept basin region maps to without text grounding.

### Research Directions

**Inference implications:**
- **Basin-aware tinting:** If threshold is stable, tint right up to boundary = maximum concept influence while staying text-interpretable. Controllable basin surfing.
- **Concept decomposition:** Mean = color/tone control. Per-token deviation from mean = texture/style control. Two separable sliders.
- **Full-spectrum tinting:** Mean tint for low-freq + proximity tint for high-freq = potentially complete concept at any prompt length.

**Training implications:**
- **Warm-start initialization:** Initialize concept tokens at concept mean of a related concept. Skip ~10k steps of basin-finding. Previous warmup tests produced worse results, but those didn't have strength control for evaluation — warmup + noise corruption strength might reveal whether the warm-started tokens actually converge faster to high-freq specialization.
- **Curriculum loss design:** Shared loss early (all tokens toward mean), divergence loss later (tokens specialize). Mirrors the natural low-freq → high-freq trajectory.
- **Training diagnostic:** Low per-token variance after full training = tokens never specialized = concept too simple for N tokens, or stuck in low-freq basin.
- **Per-token role analysis:** Compute each token's deviation from mean to identify which token learned which feature. Could inform token count decisions (do you need 4 or 8 tokens for this concept's complexity?).

---

### Final Validation: Apply Embedding Qwen — Confirmed Winner (2026-04-05)

| | |
|---|---|
| **Date** | 2026-04-05 |
| **Node** | `KinamixApplyEmbeddingQwen` (formerly Noise Corruption) |
| **Method** | Power curve mapping (curve=1.25) + norm-matched Gaussian noise corruption + magnitude suppression + noise floor (0.15) |
| **Parameters** | strength (0-1, default 0.75), seed, curve (1.0-5.0, default 1.25) |
| **Result** | **CONFIRMED — smooth 0-100% strength across multiple seeds** |
| **Evidence** | Multi-seed testing showed consistent, smooth gradient from baseline (0%) to full concept (100%). No color artifacts at any strength. Scale parameter tested and confirmed as no-op (Exp 16) — removed. |
| **Why it works** | Three mechanisms in concert: (1) `effective = strength^curve` maps 0-1 slider to perceptually useful range, (2) `corrupted = effective*tokens + (1-effective)*noise` destroys angular signature softmax locks onto, (3) `corrupted *= effective` suppresses magnitude so low-strength tokens are invisible to softmax. Below effective 0.15 (noise floor), tokens skipped entirely — no noise-dominated artifacts. |
| **Implementation** | `scaling.py:apply_noise_corrupt()` — single function, ~45 lines, no model patches, no extra forward passes |
| **Decision** | **This is the production strength control for DSCI concept embeddings on Qwen-Image/MMDiT.** |

---

## Production Parameters — Locked In (2026-04-05)

These values are empirically validated and MUST NOT be changed without re-running the full strength gradient test across multiple seeds.

| Parameter | Value | Why | Iteration that found it |
|---|---|---|---|
| **curve** | **1.25** | Maps 0-1 slider to perceptually useful range. Lower curves (1.0) compress the useful range too much. Higher curves (2.0, 3.0) push the sweet spot too high — 25% slider produced random imagery at curve=3.0 (iteration 2). curve=1.25 puts the sweet spot at slider ~50% with clean baseline below ~20%. | Exp 8, iterations 1-4 |
| **noise_floor** | **0.15** | Below effective 0.15, noise-dominated tokens at any visible magnitude create colorful interference (random color artifacts). Skipping tokens entirely below this threshold produces clean baseline instead of random art. | Exp 8, iteration 4 |
| **magnitude_suppression** | `corrupted *= effective` | Without this, noise tokens at full norm act as "random concepts" — softmax attends to them just as hard as real concept tokens. Magnitude suppression makes low-effective tokens invisible to softmax (small q·k → uniform attention → no effect). Combined with direction corruption, this is what makes the gradient smooth. | Exp 8, iteration 3 |
| **scale** | REMOVED | Magnitude-only operations are no-ops due to softmax saturation. Tested scale=1 vs scale=2 — identical images at all strengths. Direction is the only lever. | Exp 16 |

**Effective strength mapping (curve=1.25):**
```
slider  0%  → effective 0.00 → tokens skipped (baseline)
slider 15%  → effective 0.10 → below noise floor, tokens skipped
slider 20%  → effective 0.15 → noise floor threshold
slider 25%  → effective 0.18 → just above floor (subtle)
slider 50%  → effective 0.42 → moderate sweet spot
slider 75%  → effective 0.69 → strong
slider 100% → effective 1.00 → full concept
```

---

## V2 Strategy Summary (2026-04-05)

| Strategy | Status | Result | Notes |
|---|---|---|---|
| **Noise Corruption (v4)** | **WINNER — Apply Embedding Qwen** | Smooth 0-100% strength (direction only) | Exp 8+16 — directional corruption is the only mechanism that works. Scale removed as no-op. |
| ~~Output DFG + Noise Corruption~~ | Removed | Incoherent images | Exp 15 — multi-conditioning blending is fundamentally broken |
| ~~Output DFG~~ | Removed | Incoherent images — loses structure | Exp 13 — blending noise predictions from two competing compositions = muddy output |
| ~~Noise Corruption (Hybrid v6)~~ | Failed | Text-mean + noise bump — binary | Same softmax lock-on as text-mean alone |
| ~~Dual KV Scaling~~ | Removed | K+V scaling on attn1 | Exp 12 — no meaningful strength differentiation |
| ~~Corridor-Gated KV~~ | Failed | Per-token distinctiveness + KV gating | Exp 14 — no meaningful strength differentiation |
| ~~Text-mean only~~ | Failed | Binary (softmax ignores text-like tokens) | Same problem as DFG linear interpolation |
| ~~Timestep Schedule~~ | Removed | Mid-denoise discontinuity | Binary on/off per step creates incoherence |
| ~~Concept CFG~~ | Removed | Fundamentally broken | Can't separate text/concept guidance in CFG callback |
| ~~Gated attn1 (K-only)~~ | Failed | Binary (exp(0)/Z baseline) | K-scaling alone can't eliminate attention |
| ~~Latent Blend~~ | Removed | Pixel crossfade, not useful | Deleted from codebase |

---

## Proposed Experiments (Untested)

### Exp 23: Combined Noise Corruption + Proximity Tinting

| | |
|---|---|
| **Hypothesis** | Noise corruption (controls concept token strength) + proximity tinting (boosts concept presence in text tokens) are orthogonal mechanisms. Coupling them via strength should give smooth control at any prompt length. |
| **Method** | Apply noise corruption to concept tokens AND proximity tinting to text tokens, with `effective_tint = concept_tint * strength` so both weaken together. |
| **Ed's notes** | We did try this — didn't work. Maybe another way to combine them. |
| **Status** | TRIED — FAILED. Needs rethink if revisited. |

### Exp 24: Selective Text Token Noise Corruption

| | |
|---|---|
| **Hypothesis** | Instead of boosting concept signal, suppress competing text tokens. Corrupt text tokens farthest from concept (lowest cosine sim) with noise to reduce their attention pull. |
| **Method** | For each text token: compute max cosine sim to any concept token. If below threshold, lerp toward noise proportional to distance. |
| **Ed's notes** | Seems it will have similar result to Exp 23. |
| **Status** | UNTESTED — likely same failure mode as 23. Low priority. |

### Exp 25: Concept Token Interleaving

| | |
|---|---|
| **Hypothesis** | Concept tokens at end-of-sequence may suffer positional attention bias in long sequences. Interleaving concept tokens among text tokens could restore trained attention patterns. |
| **Method** | Distribute concept tokens evenly throughout the sequence instead of appending at end. |
| **Ed's notes** | Hack. |
| **Status** | UNTESTED — low priority. |

### Exp 26: Adaptive Noise Parameters by Prompt Length

| | |
|---|---|
| **Hypothesis** | Noise corruption params (curve=1.25, noise_floor=0.15) were tuned for short prompts. Long prompts need gentler curve and lower noise floor since attention share baseline is already lower. |
| **Method** | Scale curve and noise_floor inversely with prompt length ratio. |
| **Ed's notes** | Seems similar to Exp 23 — same category of approach. |
| **Status** | UNTESTED — low priority. |

### Exp 27: Negative Conditioning Asymmetric Corruption

| | |
|---|---|
| **Hypothesis** | Remove concept tokens from negative conditioning so CFG delta pushes harder toward concept: `guided = uncond + cfg * (cond_with_concept - uncond_without_concept)`. |
| **Method** | Apply maximum noise corruption (strength=0) to concept tokens in negative conditioning only. |
| **Ed's notes** | Hack — wrecks negative conditioning. |
| **Status** | UNTESTED — rejected. |

### Exp 28: Basin-Aware Auto-Tinting

| | |
|---|---|
| **Hypothesis** | Auto-compute tint to sit just below basin boundary (~0.60) for maximum concept influence while staying text-interpretable. |
| **Method** | `auto_tint = 0.60 * prompt_ratio * strength` where prompt_ratio scales with text length. |
| **Ed's notes** | Basin loses all text encoding — will not follow prompt. |
| **Status** | UNTESTED — rejected. Basin approach fundamentally incompatible with prompt adherence. |

### Exp 29: Double Block Patch — Hidden State Concept Injection

| | |
|---|---|
| **Hypothesis** | All attn1/attn2 patch points are dead ends on MMDiT. `set_model_output_block_patch` is UNet-only (dead end). But `set_model_patch("double_block")` fires AFTER each MMDiT transformer block with direct access to img/txt hidden states. Injecting concept direction as a residual into the img stream bypasses softmax entirely. |
| **Method** | Compute concept mean direction, normalize. At each transformer block, add `strength * concept_dir * mean_img_norm` as residual to all image tokens. Block range controls (block_start/block_end) allow targeting early (composition) vs late (detail) blocks. |
| **Implementation** | `KinamixDoubleBlockApply` + `KinamixDoubleBlockPatch` nodes. Patch receives `{"img": tensor, "txt": tensor, "block_index": i}`. |
| **Why** | This is the ONLY MMDiT-compatible post-block hook that fires in ComfyUI. Unlike attention patches that fight softmax, this operates on hidden states directly. |
| **Ed's notes** | This is the direction — need a different injection point. |
| **Status** | IMPLEMENTED — **awaiting test**. |

---

## New Research Directions — Unified Strength + Negative (2026-04-21)

**Product constraint (non-negotiable):** DSCI embeddings must stay TI-style — a single tiny `.pt` file (~70 KB = num_tokens × hidden_dim × 4 bytes), portable, swappable, shareable. Any "solution" that requires per-block modulation parameters, DiT weight modification, or multi-megabyte auxiliary files violates the product contract and is deprioritized regardless of technical merit.

**Reframe:** Strength and negative prompting are the same problem. Both ask "can I dial concept influence independently of the text channel?" Both fail for the same reason: concept lives INSIDE the text channel (as appended tokens competing in softmax). Any solution that gives concept its own independent pathway (separate from text-conditioned velocity, separate from softmax competition) solves both at once — **provided it respects the tiny-file constraint**.

**Why every existing strength method is a hack:**
- Magnitude scaling (Exp 1, SLERP, perp projection) — softmax normalizes it away. No-op.
- V-only, gated attn1, corridor KV — surgical softmax interventions, still binary near transitions.
- Noise corruption (winner) — WORKS by staying on-manifold and spreading concept across random directions, but it's a degradation not a scaling. Stochastic, not a clean scalar.
- Double-block residual (Exp 29) — closer to right idea (bypasses softmax) but the `strength * concept_dir * mean_img_norm` scalar is on an untrained direction, so linear-in-residual ≠ linear-in-output.

**The deeper insight:** concept tokens were trained at α=1 only. The DiT never saw "half a concept." There's no inductive bias for any α ∈ (0, 1) to mean anything continuous. You are asking the model to interpolate behavior it was never trained to interpolate.

**Therefore, truly solving strength requires one of:**
- (a) A pathway the model does respond linearly to (velocity residuals, AdaLN modulation) — runtime.
- (b) Training-time exposure to continuous α (strength as a first-class augmentation) — training.
- (c) Post-hoc distillation of the trained concept into a continuously-controllable form (LoRA α).

And (a), (b), (c) all happen to ALSO decouple concept from the text channel — which is why they solve negative prompting as a byproduct.

### Exp 30: CFG-Tri as Unified Strength Knob (verification first)

| | |
|---|---|
| **Hypothesis** | `KinamixCFGTriApply` already computes `v = v_uncond + cfg*(v_text - v_uncond) + concept_scale*(v_full - v_text)`. `concept_scale` IS a clean linear scalar on a velocity residual — exactly the shape strength should have been from the start. If the cfg_fn closure actually fires, this single node solves both problems: `cfg` governs text contrast against the user's real negative prompt, `concept_scale` governs concept strength, and the two axes are mathematically decoupled. |
| **Method** | (1) Sanity check the cfg_fn fires — add a `call_count` counter to the closure in `_make_cfg_tri_fn`, log after first step. If it doesn't fire, MMDiT is ignoring `set_model_sampler_cfg_function` (like it ignores attn2_patch) and this whole approach is dead. (2) If it fires, run a concept_scale sweep at {0, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0, 10.0} with a real negative prompt ("blurry, low quality, text"). Compare to noise-corruption + same-prompt hack. (3) Characterize smoothness: does output quality vary monotonically with concept_scale? Is there a binary cliff or a continuous gradient? |
| **Why dual** | `cfg` handles user's arbitrary negative text (CFG is doing its normal job on `v_text - v_uncond`). `concept_scale` is a linear velocity residual on `(v_full - v_text)` — the exact direction trained during DSCI. Strength = α. Negative = arbitrary. Two knobs, no competition. |
| **Cost** | 3 transformer forwards per step instead of 2. ~50% slower sampling. |
| **Failure modes to watch** | cfg_fn doesn't fire (MMDiT sampler hook incompatibility). Output goes unstable at high concept_scale (velocity residual too large to stay on the flow-matching manifold — mitigate with `concept_scale` capped at 5 initially). concept_scale behaves linearly for small values but saturates due to flow-matching dynamics not being linear in pixel space. |
| **Status** | UNTESTED — **test first, highest priority**. This is a zero-retraining, zero-new-code validation of whether the unified strength knob already exists in the codebase. |

### Exp 31: Softmax Logit Temperature on Concept Tokens

| | |
|---|---|
| **Hypothesis** | Magnitude scaling of concept K/V vectors is a no-op because softmax normalizes (Exp 1, 16). But scaling the **logits** directly — i.e., multiplying `q · k_concept / sqrt(d)` by a temperature `τ` BEFORE the softmax exponentiation — is NOT normalized away. `τ=1`: normal concept dominance. `τ=0`: concept logits → 0, attention share collapses to `1/seq_len`. `τ ∈ (0, 1)`: continuous control of concept's attention mass share. |
| **Method** | In attn1_patch, after computing Q and K but before softmax, compute `attn_scores = Q @ K.transpose(-2,-1) / sqrt(d)`. Scale the slice corresponding to concept keys: `attn_scores[..., -num_concept:] *= τ`. Then softmax normally. This is a runtime-only change to `nodes.py`. |
| **Why dual** | Combined with "concept on both rails" (Solution 2 from the earlier analysis), negative is solved. Strength is τ. Two-line patch. |
| **Why it's different from magnitude scaling** | `scale(k) * q = scale · (k · q)` — linear in magnitude. Softmax then normalizes the exp of that. `τ · (q · k)` is inside the softmax exponent: `exp(τ · q · k) / Z`, which is equivalent to temperature — a bona fide continuous knob on attention mass. |
| **Theoretical grounding** | This is mathematically equivalent to `τ` as an inverse-temperature on a subset of logits. At τ=0, concept tokens contribute `exp(0)/Z = 1/seq_len` (a fixed, small share). At τ=1, they contribute whatever softmax naturally gives. For τ ∈ (0, 1), concept attention share is a monotonic function of τ. |
| **Risk** | DiT was never trained with concept at reduced attention share — the OOD question again. Possible that τ < 1 produces uncanny-valley concept bleed instead of clean weakening. But should be smoother than binary. |
| **Status** | UNTESTED — second priority. Small code change, testable in one session. |

### Exp 32: Post-Hoc Concept → LoRA Distillation (α-gated) — **DEPRIORITIZED: violates tiny-file constraint**

| | |
|---|---|
| **Hypothesis** | Take the trained concept tokens as-is. Distill their effect into a low-rank LoRA on DiT attention/MLP projections, where LoRA alpha is a first-class continuous scalar. Inference runs with LoRA alpha ∈ [0, 1] (or beyond) as strength. Negative rail runs with alpha=0. Gandikota's Concept Sliders demonstrated smooth strength with LoRA alpha — we'd just be distilling OUR concept into THEIR proven vehicle. |
| **Why dual** | LoRA alpha is a continuous scalar that works smoothly. Negative is resolved because LoRA doesn't touch the negative pass at all. Both problems evaporate. |
| **Constraint violation** | LoRA files are MB-scale, not KB-scale embeddings. Breaks the TI-portability contract. Users can't share/swap concepts as tiny `.pt` files. Documented here for completeness but not a viable product direction. |
| **Status** | NOT PURSUING — violates product contract. Keep in log in case constraint ever relaxes. |

### Exp 33: CFG-Invariant + Angularly-Stable Concept Training — **PRIMARY TRAINING DIRECTION**

**Respects tiny-file constraint.** No new parameters, no architecture changes. All improvement happens in the loss function. Output file is still `num_tokens × hidden_dim` concept tokens.

| | |
|---|---|
| **Core hypothesis** | The root cause of BOTH negative-prompt failure AND strength non-linearity is the same: concept direction `d = v_full - v_text` was trained only under one specific condition (same-text subtraction at α=1). Train `d` to be well-behaved across conditions and both problems resolve simultaneously. |
| **What "well-behaved" means** | Two properties: **(1) CFG-invariant** — `d` points in the same direction regardless of what negative text is subtracted. **(2) Angularly stable** — `d` points in approximately the same direction across different positive texts and different timesteps. Angular stability is what makes `α·d` a clean strength scalar at inference. |
| **Training method** | In `cfg_aware_loss.py`, add two loss terms on top of existing flow-matching loss: **(a) CFG-invariance term:** sample distractor `other_text`, compute `v_distractor = DiT(x_t, t, other_text)` (no grad), enforce `cos_sim(v_full - v_distractor, d_true) > threshold`. Forces concept direction to survive arbitrary negative subtraction. **(b) Angular stability term:** at each step, compute `d` against two different positive texts from the template pool (`v_full_A - v_text_A` and `v_full_B - v_text_B`). Enforce `cos_sim(d_A, d_B) > threshold`. Forces concept direction to be a canonical, text-agnostic vector in velocity space. |
| **How this addresses NEGATIVE** | CFG-invariance term trains `d` to be recoverable from `v_full - v_ANY_text`. At inference, CFG subtracts positive from user's real negative; the concept component of that delta still points along `d`. Concept survives arbitrary negative. |
| **How this addresses STRENGTH** | Angular stability term makes `d` a canonical direction. Once `d` is stable, the inference-time mechanism `v_text + α·d` (as implemented in Exp 30's CFG-Tri) is mathematically clean: α is a linear scalar on a well-defined velocity vector. Because `d` is stable across timesteps, α=0.5 produces consistent "half-strength" behavior throughout the denoising trajectory instead of jittering. Strength becomes smooth as a byproduct of angular stability. Critically: **no new parameters** — the concept tokens are the same shape, the tiny file unchanged, strength is a pure inference-time knob against the trained-to-be-stable `d`. |
| **Optional third term — explicit strength supervision** | If angular stability alone isn't enough, add: sample α ~ U(0, 1), compute `v_mixed = v_text + α·d.detach()`, decode partway via flow scheduler, add a perceptual consistency loss (e.g., DINO features between consecutive α values should vary smoothly). This directly supervises that the velocity-residual interpolation produces perceptually smooth outputs. Still no new parameters. |
| **Cost** | CFG-invariance term: one extra forward per step (~33-50% more training compute). Angular stability term: one extra forward per step (another positive text). Total: ~2x training time. Can be mitigated by sampling each extra term every K steps. Requires retrain from scratch (or resume — the existing concept tokens might be a bad init because they learned direction-collapse under same-text). |
| **Open questions** | Distractor source: random COCO captions? Semantically distant within a taxonomy? Adversarially chosen? Threshold values for cos_sim — start at 0.7 and anneal up? Template pool size for angular stability (current is 5 templates, might need 20+ for real diversity)? Whether to apply extra terms across all timesteps or focus on mid-range `t ∈ [0.3, 0.7]` where concept direction matters most? |
| **Success criterion** | (1) Negative prompt with unrelated text ("blurry, low quality") doesn't collapse concept — stylization survives at cfg=3-7. (2) `concept_scale` sweep in CFG-Tri {0.0, 0.25, 0.5, 0.75, 1.0, 2.0, 3.5} produces visibly monotonic, smooth strength progression. Both measurable before and after the retrain. |
| **Status** | UNTESTED — **primary training-direction priority**. Respects tiny-file constraint. Solves both problems. Next training cycle. |

#### Exp 33 — In-Flight Telemetry (log these, watch these)

Without targeted logging, a Exp 33 retrain looks like any other training run — losses trend down and you have no idea whether `d` is actually becoming CFG-invariant or angularly stable until you generate images at the end. Log the following every ~10 steps so convergence (or collapse) is visible in real time.

**Primary signals — the two properties we're training for:**

| Metric | How to compute | What you want to see | Red flag |
|---|---|---|---|
| `cfg_invariance_cos` | `cos_sim(v_full - v_distractor, d_true)` averaged over batch | Rises from ~0.2-0.4 at init → 0.7+ by mid-training | Stays below 0.4 after 1k steps → CFG-invariance loss isn't engaging; raise its weight |
| `angular_stability_cos` | `cos_sim(d_textA, d_textB)` averaged over batch | Rises from ~0.5 at init → 0.85+ by mid-training | Stays below 0.6 after 1k steps → `d` still text-dependent; concept will have jagged strength behavior |
| `d_magnitude_ratio` | `mean(||d||) / mean(||v_text||)` | Stays roughly flat in 0.2-1.0 range | Collapses toward 0 → concept is being trained AWAY by aux losses; lower aux weights |
| `d_temporal_cos` | cos_sim of `d` at `t=0.3` vs `t=0.7` for same prompt | Rises to 0.7+ — confirms direction is stable across denoising trajectory | Low or oscillating → strength won't be smooth across sampling steps |

**Secondary signals — sanity checks:**

| Metric | What it catches |
|---|---|
| Per-term loss curves: `flow_loss`, `cfg_inv_loss`, `ang_stab_loss` plotted separately | If `flow_loss` starts rising while aux losses fall, you're trading reconstruction quality for direction cleanliness — aux weights too high |
| `distractor_cos` — `cos_sim(v_text, v_distractor)` distribution | If it's consistently high (>0.9), distractors are too semantically close to training prompts and the CFG-invariance term is trivially satisfied. Resample from a more diverse pool |
| `||concept_tokens||` per token | Should stay in range similar to text hidden states (~2-5). Runaway growth → training instability. Collapse → dead tokens |
| Angular distance between consecutive concept tokens | If all tokens converge to the same direction (`cos_sim → 1`), you have 1 effective token; if they diverge to orthogonal (`cos_sim → 0`), you have N independent concepts fighting |

**Periodic validation (every 500 steps, ~30 sec each):**

Generate 3 test images with a fixed seed:
1. `concept_scale = 0.0` — should look like pure text prompt (baseline)
2. `concept_scale = 1.0` — should look like moderate concept
3. `concept_scale = 3.5` — should look like full concept (current training-time magnitude)

Log `concept_scale_monotonicity` = whether a cheap perceptual metric (e.g., DINO embedding distance from baseline) increases monotonically across the three scales. If monotonicity breaks, strength isn't scalable yet — keep training or adjust weights.

Also generate one image with a **real negative prompt** ("blurry, low quality, text, watermark") at `cfg=5.0, concept_scale=3.5`. Compare to same-prompt-as-positive baseline. If concept survives the real negative: negative problem solved. If it collapses: CFG-invariance hasn't converged yet.

**Compact log line format** (one line per step, tail-friendly):

```
[step 2340] flow=0.0421 cfg_inv=0.0183 ang_stab=0.0094 | cos_inv=0.71 cos_ang=0.82 d_mag=0.48 d_temp=0.74
```

**Early-termination criteria** (save time on bad runs):
- After 2k steps, if `cos_inv < 0.5` and `cos_ang < 0.6`, the aux losses aren't effective — kill and adjust weights or distractor sampling.
- After 500 steps, if `d_magnitude_ratio < 0.05`, concept is being destroyed — kill immediately, lower aux weights by 10x.

**Implementation sketch** (in `cfg_aware_loss.py` or a new `telemetry.py`):

```python
@torch.no_grad()
def compute_telemetry(v_full, v_text, v_distractor, v_text_alt, v_full_alt):
    d_true = v_full - v_text
    d_alt  = v_full_alt - v_text_alt
    d_cfg  = v_full - v_distractor
    return {
        "cfg_invariance_cos":  cos(d_cfg, d_true).mean().item(),
        "angular_stability_cos": cos(d_true, d_alt).mean().item(),
        "d_magnitude_ratio": (d_true.norm(dim=-1).mean() / v_text.norm(dim=-1).mean()).item(),
    }
```

The telemetry forward passes are not strictly free — but `v_distractor` and `v_text_alt` are already being computed for the loss terms, so telemetry is effectively zero extra compute if we just capture the right tensors.

### Exp 34: AdaLN Concept Modulation — **DEPRIORITIZED: violates tiny-file constraint**

| | |
|---|---|
| **Hypothesis** | MMDiT already uses AdaLN for text conditioning. Move concept into per-block `Δγ, Δβ` deltas, trained with α ~ U(0,1) so α becomes a first-class continuous strength parameter. Solves both negative and strength by construction because concept is in a separate pathway from text. |
| **Constraint violation** | Per-block modulation: 60 blocks × 2 × 3584 dims × 4 bytes ≈ 1.7 MB per concept. That's ~24x the size of a TI-style embedding (~70 KB). Also requires a DiT block-forward hook, meaning it's not a portable token tensor anymore — it's bound to the specific MMDiT architecture. Breaks the "drop this `.pt` in a folder and it just works" promise. |
| **Why it's kept in the log** | The THEORY is still the cleanest solution. If the constraint ever relaxes (e.g., we accept "medium file" products for professional users), this is the direction with the highest ceiling. |
| **Status** | NOT PURSUING — violates product contract. |

### Test priority rationale (2026-04-21, revised)

| Exp | Effort | Addresses | TI-tiny-file? | Priority |
|---|---|---|---|---|
| 30 | Zero — verify existing CFG-Tri code fires | Both | Yes | **1st** |
| 31 | ~20 lines in attn1 patch | Both (+ Solution 2 for negative) | Yes | **2nd** |
| 33 | 2x training compute, loss-only changes | **Both** via angular-stable `d` + CFG-Tri | **Yes** | **3rd — primary retrain direction** |
| 32 | — | — | **No — LoRA** | Not pursuing |
| 34 | — | — | **No — per-block params** | Not pursuing |

**Sequencing:**
1. **Exp 30 first (sanity).** If CFG-Tri's `cfg_fn` doesn't fire on Qwen-Image's sampler, the entire velocity-residual strategy is dead and we need to know before designing training experiments on top of it.
2. **Exp 31 second (cheap test).** If softmax logit temperature gives a clean continuous knob with current embeddings, the strength half is solved at inference with no retraining. Combined with concept-on-both-rails for negative, you may have a full solution on existing embeddings.
3. **Exp 33 third (the primary training direction).** Retrain with CFG-invariance + angular-stability loss terms. The output embedding is the same shape — still a tiny `.pt`. Strength emerges from angular stability + CFG-Tri inference wiring. Negative emerges from CFG-invariance. Both problems solved inside the product contract.

**Key insight re-stated:** Exp 30 is the strength *mechanism* (velocity residual scaling). Exp 33 is what makes it *smooth* (angularly stable `d`). They're two halves of the same solution — one at inference, one at training. The tiny file is preserved throughout.

### Exp 30 — Result (2026-04-22)

**Embedding:** `airbrush1_8000.safetensors` (num_concept=5, dim=3584)
**Setup:** Qwen-Image fp8, euler/simple, 20 steps, 1024², seed=42, `cfg=4.0`, real negative prompt "blurry, low quality, text, watermark".
**Sweep:** `concept_scale ∈ {0.0, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0, 10.0}`.

**Verdict: mechanism validated, smoothness refuted — exactly the split the hypothesis predicted.**

| Check | Outcome |
|---|---|
| Does `set_model_sampler_cfg_function` fire on MMDiT? | **Yes.** `[Kinamix CFG-Tri] cfg_fn fired (step 1)` logs each job. Velocity-residual strategy is not architecturally blocked (unlike `attn2_*` patches). |
| Does the 3-pass math run end-to-end without crashing? | **Yes** — after two bug fixes (see below). |
| Does `concept_scale` produce a smooth, monotonic strength ramp? | **No.** cs ∈ {0.0, 0.5, 1.0, 2.0} all look like slight variations of the baseline portrait — concept barely present. At cs=3.5 the output **snaps** into a photographic basin (phase shift, not a gradient). cs=5.0 and cs=7.0 explore the concept basin productively. cs=10.0 degrades into "overwhelming blue weirdness" — the upper edge where the velocity residual pushes off-manifold. |
| Does above-training-magnitude cs blow out? | Stable in {5, 7}; **degrades at 10** (blue cast, loss of coherence). Usable range appears to be roughly cs ∈ [3.5, 7], with the concept basin entered at ~3.5 and coherence breaking down somewhere between 7 and 10. |
| Cost | ~89 s per job on A4500 (warm model), vs ~60 s for 2-pass baseline — ~50% slower, matching the "3 forwards instead of 2" prediction. |

**Why the phase shift is expected, not a bug:** Concept tokens were trained at α=1 only. The DiT has no inductive bias for fractional α to mean "partial concept" — there's nothing in training that says α=0.5 should look halfway between baseline and concept. The sharp transition at cs≈3.5 is the basin boundary; below it the text basin wins, above it the concept basin wins. This is the same failure class as every other strength method on these embeddings — it's a property of *how the embeddings were trained*, not of the CFG-Tri inference formula.

**What this means for the Exp 33 plan:** unchanged and strengthened. The mechanism (`α·d` velocity residual) is correct and the infrastructure is ready; it's `d` itself that isn't yet a canonical direction. Angular stability loss is exactly the term that would collapse the basin boundary into a continuous gradient. Exp 33 can now proceed against a working inference rig.

#### Bugs found and fixed during Exp 30

The original `cfg_tri_nodes.py` compiled and unit-tested cleanly but had two independent defects that only surface on a real MMDiT sample — the tests stubbed `comfy.samplers.calc_cond_batch`, so neither the cond-format contract nor the epsilon/x0 contract was exercised.

1. **Raw-cond vs processed-cond format mismatch** — `calc_cond_batch` expects its `conds` argument to be the *processed* list (dicts with `model_conds`, `cross_attn`, `uuid`), not the raw `[(tensor, metadata), …]` form from `CLIPTextEncode`. The closure was snapshotting the raw form in `execute()` and passing it through, which crashed inside `get_area_and_mult` with `TypeError: list indices must be integers or slices, not str`. **Fix:** stop snapshotting text_only_cond at node-build time; instead derive it at cfg-time from `args["input_cond"]` (the processed positive cond ComfyUI hands to the `sampler_cfg_function`) by slicing the trailing `num_concept` tokens off each `CONDCrossAttn` tensor in `model_conds`. No re-encoding needed.

2. **x0-form vs epsilon-form return type** — `sampler_cfg_function` is called as `cfg_result = x - fn(args)`; i.e. the callback must return **epsilon** (noise prediction), and ComfyUI inverts it into x0. The existing code read `cond_denoised`/`uncond_denoised` (x0), combined them in x0-space, and returned that — so ComfyUI's `x - (x0-form combination)` produced garbage, and the sampler denoised in the wrong direction. Symptom: every output was pure noise, including cs=0.0 (which should be equivalent to vanilla CFG and therefore a clean portrait). **Fix:** work in epsilon space throughout — read `args["cond"]` and `args["uncond"]` (already epsilon-form), convert the extra text-only forward via `eps_text = x - x0_text`, and return the 3-way combine in epsilon space. Reference implementation pattern: `comfy_extras/nodes_video_model.py::linear_cfg`.

Both fixes landed together with:
- A `_strip_concept_from_processed_cond` helper (covered by unit tests for seq-dim slicing, mask handling, and no-op pass-through on pooled / scalar conds).
- A round-trip test verifying `x - fn(args)` at `concept_scale=0.0` reproduces the standard CFG formula in x0 space — guards against epsilon/x0 confusion regressing.
- An end-to-end test that feeds a realistic processed `input_cond` shape through the closure (would have caught bug #1 if it had existed originally).

Tests: 18/18 pass after fixes. Sanity run (cs=3.5): 192 s cold, 89 s warm, image renders correctly.

---

### Exp 33 — Kickoff: airbrush_test8_negative (2026-04-22)

Training run wired in `kinamix-labs-vector` as `airbrush_test8_negative`. All
loss infrastructure, telemetry, and distractor pool live in that repo; this
log section is a pointer so future research checks land in the right place.

**Where the code lives:**

| Component | Path |
|---|---|
| Loss implementation | `kinamix-labs-vector/modules/cfg_aware_loss.py` (extended) |
| Distractor pool | `kinamix-labs-vector/modules/distractor_pool.py` (new) |
| Pool data | `kinamix-labs-vector/data/distractors_negatives.txt` (new) |
| Training loop | `kinamix-labs-vector/train_dsci.py` (extended) |
| kef experiment | `kinamix-labs-vector/experiments/airbrush_test8_negative.py` |
| Run script | `kinamix-labs-vector/scripts/run_airbrush_test8_negative.sh` |
| Plan doc | `kinamix-labs-vector/docs/superpowers/plans/2026-04-22-airbrush-test8-negative.md` |
| Unit tests | `kinamix-labs-vector/tests/test_cfg_invariance_loss.py`, `tests/test_distractor_pool.py` |

**Grid (1×3 strategy axis, 1500 steps each, 5 tokens, LR 1.85e-4, constant):**

- **A: baseline_dmag_cda_tid** — existing DMag+CDA+TID floor (the airbrush_test6 inheritance).
- **B: cfg_inv_only** — +`cfg_inv_weight=0.5` with the categorized distractor pool. Isolates negative-prompt robustness.
- **C: cfg_inv_ang_stab** — +`ang_stab_weight=0.3`. Full Exp 33 stack.

Init from scratch (existing checkpoints learned direction-collapse under
same-text CFG — bad init for CFG-invariant objective).

**Distractor pool** (50/20/15/10/5 quality/extended/content/style/empty) was
chosen after reviewing that `v_uncond` at inference is dominated by standard
user negatives, not arbitrary captions. Category mix gives both inference-
distribution match AND enough text variety to keep `d` truly text-agnostic.

**Telemetry bucketed by category** (`cfg_inv_cos_quality`, `..._extended`,
`..._content`, `..._style`, `..._empty`) so we can see per-bucket whether
`d` is surviving the distributions that actually matter at inference.

**Kill switches:** per §"In-Flight Telemetry" above — `d_magnitude_ratio`
floor at 500 steps, joint `cos_inv`/`cos_ang` floor at 2000 steps.

**Validation against this node** (once training completes):

```
KinamixCFGTriApply + each checkpoint @ cfg=5, concept_scale=3.5, negative ∈ {
    "",
    "blurry, low quality",
    "blurry, low quality, text, watermark, deformed, bad anatomy, jpeg artifacts",
    "plastic, artificial, cartoon, 3d render"
}
```

Cell C passes all four; cell B must pass the first three; cell A is the
regression baseline. Also sweep `concept_scale ∈ {0, 0.25, 0.5, 0.75, 1.0,
2.0, 3.5}` against `""` to evaluate smoothness.

**Results target:** Append §"Exp 33 — Results" below this section with the
verdict and any weight/pool adjustments for v2.

---

### MMDiT Patch Point Investigation (2026-04-05)

Comprehensive audit of ComfyUI model patch points for Qwen-Image/Flux:

| Patch Point | MMDiT? | Tested? | Result |
|---|---|---|---|
| `set_model_attn1_patch` | Fires | Yes (Exp 11,12,14) | Binary — softmax locks on |
| `set_model_attn1_output_patch` | Never fires | Yes (Exp 22) | No-op on fused attention |
| `set_model_attn2_patch` | Never fires | Yes (Exp 4,5) | No-op — no cross-attention in MMDiT |
| `set_model_attn2_replace` | Never fires | Yes (Exp 5) | No-op |
| `set_model_output_block_patch` | **UNet-only** | Investigated | Dead end — does not exist for MMDiT |
| `set_model_input_block_patch` | **UNet-only** | Investigated | Dead end — no input blocks in MMDiT |
| **`set_model_patch_replace("dit", "double_block", i)`** | **Fires** | **Exp 29** | **Works** — per-block hidden state injection, see below |
| `set_model_post_input_patch` | **Fires** | **Exp 30** | Fires once but compounds through network, see below |
| `set_model_unet_function_wrapper` | Fires | Not tested | Wraps entire forward pass |

### Exp 29: Double Block Patch — WORKS (2026-04-05)

| Field | Detail |
|---|---|
| **Result** | **WORKS** — patch fires on all 19 transformer blocks. Visible concept injection at strength 0.05–0.10. |
| **Critical fix** | `set_model_patch("double_block")` stores in `patches["double_block"]` but MMDiT reads from `patches_replace["dit"][("double_block", i)]`. Must use `set_model_patch_replace(patch_fn, "dit", "double_block", i)` — args are `(patch, name, block_name, number)` where `name="dit"`. |
| **Patch signature** | `patch(args_dict, extra_args_dict) → output_dict` where `args_dict = {"img": x, "txt": context, "vec": c_mod, "transformer_options": ...}` and `extra_args_dict = {"original_block": block_wrap}`. Must call `extra_args["original_block"](args)` first, then modify output. |
| **Findings** | Strength 0.05–0.10 produces visible style transfer. 0.25 degrades signal. 0.50 destroys image (blown out pink/red). Per-block strength = `strength / num_active_blocks` prevents compounding. |
| **Limitation** | Hard to separate db effect from conditioning signal. At Qwen str=0.25 + db=0.10, results look similar to Qwen str=0.25 alone — the conditioning already carries significant concept. The db appears to amplify existing signal rather than provide independent control. |
| **Status** | Working but experimental. Needs more investigation to understand independent contribution. |

### Exp 30: Post Input Patch — WORKS but impractical (2026-04-05)

| Field | Detail |
|---|---|
| **Result** | **Fires** but degrades fast. Single injection before attention compounds through all 19 blocks. |
| **Critical fix** | `post_input` patches take a single dict arg: `patch({"img": tensor, "txt": tensor, "img_ids": ..., "txt_ids": ..., "transformer_options": ...}) → dict`. No `extra_args`. |
| **Findings** | pi=0.10 looks similar to baseline. pi=0.20 shifts palette to heavy blue/purple, text artifacts appear, sunflowers disappear. pi=0.30 washes out entirely. |
| **Why it fails** | Modifies hidden states *before* any attention. The concept residual gets amplified through all 19 transformer blocks. Conceptually single injection but functionally compounds through the network. Less controllable than double_block because you can't target specific blocks. |
| **Status** | Not recommended. Too crude for production use. |

### Experiment Summary — Intervention Point Comparison (2026-04-05)

Full testing session comparing all available concept injection strategies on Qwen-Image MMDiT:

**Production-ready:**

| Strategy | Mechanism | Sweet spot | Prompt preservation | Notes |
|---|---|---|---|---|
| **Noise corruption (strength)** | Noise-corrupt concept tokens in conditioning | 0.25–1.0 | Excellent | Baseline, smooth ramp |
| **Proximity tinting (concept_tint)** | Tint text tokens toward concept direction based on cosine proximity | 0.3–0.98 | Excellent up to ~1.0 | Pushed phase boundary from 0.55→1.0. Best style transfer at 0.9–0.98 |
| **Strength + tint combined** | Independent, composable controls | tint=0.6–0.9 × str=0.25–0.8 | Excellent | Two orthogonal knobs |

**Experimental / limited:**

| Strategy | Mechanism | Sweet spot | Issue |
|---|---|---|---|
| **Double block patch** | Concept residual into img hidden states at each transformer block | 0.05–0.10 | Works but hard to separate from conditioning signal |
| **Post input patch** | Single concept residual before attention | ~0.10 only | Compounds through network, degrades fast |
| **Activation steering (attn1_output)** | Concept residual on attn1 output | N/A | No-op on MMDiT — never fires |
| **Scale (removed)** | Magnitude multiplier on concept tokens | N/A | Removed — superseded by tint |
| **Token repeat (removed)** | Repeat concept tokens to match prompt length | N/A | Removed — superseded by prompt_adapt |

**Key finding — Phase boundary ablation:**

Without proximity tinting, concept_tint hits a sharp phase boundary at ~0.55 where the scene collapses entirely (basin boundary). With proximity tinting, the boundary extends to ~1.0 — full concept aesthetic with all prompt elements preserved. The boundary is:
- **Sharp** (not gradual) — consistent with a basin boundary in conditioning space
- **Seed-stable** — both seeds tested cross at the same tint value
- **Prompt-length dependent** — short prompts cross sooner (fewer text tokens pulling back toward text basin)
- **Pushed by proximity tinting** — from ~0.55 to ~1.0, a massive improvement in usable range

---

## References

- arXiv:2603.17998 — "The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous Image Steering"
- arXiv:2505.12677 — CURE: Concept Unlearning via Orthogonal Representation Editing
- arXiv:2410.02710 — SteerDiff: Steering towards Safe Text-to-Image Diffusion Models
- arXiv:2511.00103 — FreeSliders: Training-Free Concept Sliders
- Gandikota et al. (ECCV 2024) — Concept Sliders: LoRA Adaptors for Precise Control in Diffusion Models
- arXiv:2308.06721 — IP-Adapter: Text Compatible Image Prompt Adapter (decoupled cross-attention, smooth strength via output scaling)
- Attention Interpolation for Text-to-Image Diffusion (NeurIPS 2024) — inner/outer interpolation of attention outputs
- arXiv:2502.05606 — FreeBlend: Staged Feedback-Driven Interpolation (Feb 2025)
- DiG: Gated Linear Attention for Diffusion (CVPR 2025) — removes softmax entirely via gated linear attention
- Differential Diffusion (CGF 2025) — per-pixel strength maps
