# Strength Scaling Strategies

> **STATUS (2026-04-04):** All three approaches implemented and tested. SLERP and Ortho show the same binary behavior as DFG — the conditioning-space softmax invariance problem makes ALL pre-KSampler approaches effectively binary for DSCI embeddings. V-Only patch needs debugging (may not be firing on MMDiT attention blocks). See `strength-scaling-next-gen.md` for next-gen strategies that operate post-softmax.

## The Problem

Naive embedding interpolation (`lerp(text_cond, concept_cond, strength)`) doesn't produce smooth strength control. Softmax attention normalizes away magnitude differences — it only cares about *relative similarity* between query-key pairs, not absolute scale. The result is effectively binary: 0 = off, anything above ~0.1 = full on.

This applies to any architecture that uses softmax attention for conditioning (Flux, Qwen-Image, SD3, SDXL).

## Scope

Target architectures: **Flux 2 Klein** and **Qwen-Image** (both MMDiT / joint-attention).

Three strategies, shipped as four ComfyUI nodes. Two operate on conditioning (pre-KSampler, zero cost). One operates on the model pathway (like IP-Adapter — patches attention, compatible with any KSampler).

---

## Approach 1: SLERP Interpolation

**⚠️ TESTED: Shows some strength effect but still near-binary. 0.25 ≈ 1.00.**

Instead of linear interpolation (which shrinks magnitude), interpolate along the hypersphere between text and concept conditioning vectors. This preserves the norm while rotating the direction.

```
# Pseudocode
def slerp(t, v0, v1):
    v0_norm = v0 / norm(v0)
    v1_norm = v1 / norm(v1)
    omega = arccos(dot(v0_norm, v1_norm))
    return (sin((1-t)*omega) / sin(omega)) * v0 + (sin(t*omega) / sin(omega)) * v1

scaled_cond = slerp(strength, text_cond, concept_cond)
```

**Why it works:** Changes the *direction* of keys in embedding space rather than their magnitude. Softmax responds to angular differences more gradually than magnitude differences. The transition is continuous and perceptually uniform.

**Verified on:** SD3, Flux.dev, Qwen-Image (arXiv:2603.17998 — "The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous Image Steering").

**Limitations:** Requires both endpoints (text-only and text+concept) to be representable. Some model biases prevent effective steering between certain concept poles.

**ComfyUI:** `Conditioning (Slerp)` node in Vector_Sculptor_ComfyUI already implements this.

---

## Approach 2: Orthogonal Projection Decomposition

**❌ TESTED: Binary. Even strength=0 showed concept applied. Scaling the perpendicular component still preserves enough directional signal for softmax to lock on.**

Decompose the concept embedding into the component parallel to the text embedding and the component perpendicular to it. The perpendicular component is the concept's *unique contribution* — what makes it different from the text. Scale only that.

```
# Pseudocode
def orthogonal_scale(text_cond, concept_cond, strength):
    # Project concept onto text direction
    parallel = (dot(concept_cond, text_cond) / dot(text_cond, text_cond)) * text_cond
    # Perpendicular = the concept-specific signal
    perp = concept_cond - parallel
    # Scale only the unique contribution
    return text_cond + strength * perp
```

**Why it works:** The perpendicular component controls the angular distance between concept and text in embedding space. Scaling it produces a smooth rotation away from pure text, which softmax responds to more gradually than magnitude changes. At strength=0 you get pure text conditioning. At strength=1 you get the full concept.

**Limitations:** Works best for concepts with clear directional structure (styles, objects). May need per-concept tuning of the scaling range. SVD can be used upfront to identify the most meaningful orthogonal directions if needed.

**References:** CURE (arXiv:2505.12677), SteerDiff (arXiv:2410.02710).

---

## Approach 3: V-Only Scaling (Model Patch)

**⚠️ TESTED: strength=0 works correctly, any s>0 shows full concept. Patch may not fire on all MMDiT layers. Debug verification needed — see `strength-scaling-next-gen.md`.**

Patch the model's attention so that concept tokens' K (key) vectors are replaced with their text-equivalent keys, while V (value) vectors are interpolated: `V_eff = V_text + strength * (V_concept - V_text)`. Attention routing is determined entirely by text — the concept only influences what gets *read*, not *where attention looks*. Since the weighted sum of V is a linear operation (post-softmax), strength maps 1:1 to output contribution.

This is how IP-Adapter works internally. It patches the MODEL, not the KSampler — meaning it's compatible with any sampler node. Two nodes required: one to prepare the embedding, one to patch the model.

```
# Pseudocode — inside patched attention
def patched_attn(q, k_text, v_text, k_concept, v_concept, strength):
    # Routing uses text keys only — concept keys ignored
    attn_weights = softmax(q @ k_text.T / sqrt(d))
    # Text output
    text_out = attn_weights @ v_text
    # Concept output uses same routing but concept values
    concept_out = attn_weights @ v_concept
    # Linear blend
    return text_out + strength * (concept_out - text_out)
```

**Why it works:** Softmax never sees the concept tokens. It routes based on text keys only. The concept's contribution enters purely through V, which is linearly scaled after softmax has already done its normalization. Strength is genuinely linear across the full 0–1 range.

**Limitations:** Requires two nodes (Apply Embedding + Model Patch) instead of one. The model patch hooks into attention internals, so it has a dependency on the model's attention implementation — needs to be tested per architecture. May need separate attention processor classes for Flux vs Qwen-Image if their attention interfaces differ.

---

## Comparison

| Approach | Node Type | Linear Response | Complexity | MMDiT Verified | Best For |
|---|---|---|---|---|---|
| SLERP | CONDITIONING | Smooth, perceptually uniform | Low | Yes (Flux, Qwen) | Default — works everywhere |
| Orthogonal Projection | CONDITIONING | Linear by construction | Medium | No (theoretically compatible) | Precise concept isolation |
| V-Only | MODEL + CONDITIONING | Perfectly linear | Higher | Yes (IP-Adapter pattern) | Maximum quality, advanced users |

---

## Node Implementation Plan

### Node 1: Apply Embedding SLERP

**Type:** Conditioning node
**Inputs:** `text_conditioning` (CONDITIONING), `concept_conditioning` (CONDITIONING), `strength` (FLOAT, 0.0–1.0, default 0.5)
**Output:** `conditioning` (CONDITIONING)

Performs spherical interpolation between text-only and text+concept conditioning tensors. Operates per-token across the embedding sequence. Mirrors the existing DFG workflow — positive conditioning has the embedding, negative/reference does not. The node replaces the positive with the SLERP'd result.

Fallback: when the angle between vectors is near-zero (concept ≈ text), degrade gracefully to linear interpolation to avoid division-by-zero in the sin terms.

### Node 2: Apply Embedding Ortho

**Type:** Conditioning node
**Inputs:** `text_conditioning` (CONDITIONING), `concept_conditioning` (CONDITIONING), `strength` (FLOAT, 0.0–1.0, default 1.0)
**Output:** `conditioning` (CONDITIONING)

Decomposes each concept token embedding into parallel (shared with text) and perpendicular (concept-unique) components. Scales only the perpendicular component by strength, reconstructs: `output = text + strength * perp`. With 5 trained concept tokens this is a clean per-token operation.

Design note: the projection is computed per-token — each of the 5 concept tokens is independently decomposed against its positional counterpart in the text-only conditioning. Tokens beyond the concept range pass through unchanged.

### Node 3: Apply Embedding V-Only

**Type:** Conditioning node (prepares embedding metadata)
**Inputs:** `text_conditioning` (CONDITIONING), `concept_conditioning` (CONDITIONING), `strength` (FLOAT, 0.0–1.0, default 0.5)
**Output:** `conditioning` (CONDITIONING)

Prepares the conditioning by storing both text-only and concept V projection targets as metadata on the conditioning tensor. Does not modify the conditioning itself — the actual V blending happens in the model patch. This node's job is to package the inputs so the model node can access them.

### Node 4: Embedding Model Patch

**Type:** Model node (patches attention)
**Inputs:** `model` (MODEL), `conditioning` (CONDITIONING from Node 3)
**Output:** `model` (MODEL)

Patches the model's attention layers to intercept V projections for concept tokens. Uses the IP-Adapter pattern: `model.set_model_attn2_patch()` or equivalent ComfyUI model patching API. During attention, concept token keys are replaced with text keys (so routing is text-only), and values are blended: `V_text + strength * (V_concept - V_text)`.

Architecture-specific: may need separate attention processor implementations for Flux 2 Klein (double-stream + single-stream blocks) vs Qwen-Image (double-stream MMDiT). The patch should detect which architecture is loaded and apply the correct processor.

---

## Recommended Workflow

**Simple (one node, zero cost):**
`CLIP Encode → Apply Embedding SLERP → KSampler`
Uses existing DFG-style dual conditioning. Good default for most users.

**Precise (one node, zero cost):**
`CLIP Encode → Apply Embedding Ortho → KSampler`
For users who want to isolate concept contribution specifically. Try if SLERP shows nonlinearities for certain concepts.

**Maximum quality (two nodes, model patch):**
`CLIP Encode → Apply Embedding V-Only → KSampler`
`Model → Embedding Model Patch → KSampler`
Perfectly linear strength. Same topology as IP-Adapter workflows — users familiar with IP-Adapter will recognize the pattern.

---

## Approaches Considered and Rejected

These work but were excluded for specific reasons:

- **Prompt Weighting (magnitude scaling):** Partially linear due to V path, but K path is still subject to softmax. Produces a dead zone around 0.95–1.05 and saturates above ~1.5. Not smooth enough for a dedicated strength control.
- **CFG Decomposition in Noise Space:** Three denoiser passes. Cleanest separation but highest cost.
- **Pre-softmax Attention Score Masking:** Single pass but requires patching attention internals like V-only, without V-only's theoretical guarantees. Smoother than magnitude scaling but still nonlinear.
- **FreeSliders (Gandikota et al.):** Three forward passes per step. Smooth and model-agnostic but 3x inference cost.

---

## Key Learning (2026-04-04)

All conditioning-space approaches share the same fundamental limitation: the `text_only` baseline uses zero-padding in concept positions. This means:

```
interpolated_concept = zeros * (1-s) + concept * s = concept * s
```

This is pure magnitude scaling. Cosine similarity between `concept * s` and `concept` is 1.0 for any s > 0. Softmax attention only responds to direction, not magnitude. Therefore all conditioning-space methods are effectively binary.

**The path forward** requires operating INSIDE or AFTER the softmax computation. See `strength-scaling-next-gen.md` for post-softmax gating (numerically verified linear response) and other model-patch strategies.

---

## References

- arXiv:2603.17998 — "The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous Image Steering"
- arXiv:2505.12677 — CURE: Concept Unlearning via Orthogonal Representation Editing
- arXiv:2410.02710 — SteerDiff: Steering towards Safe Text-to-Image Diffusion Models
- arXiv:2511.00103 — FreeSliders: Training-Free Concept Sliders
- Gandikota et al. (ECCV 2024) — Concept Sliders: LoRA Adaptors for Precise Control in Diffusion Models
