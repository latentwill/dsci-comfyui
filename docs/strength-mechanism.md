# Strength Mechanism — DFG Interpolation

**Date:** 2026-04-03
**Status:** Validated — works but range compressed to 0.01-0.05. See `strength-scaling-next-gen.md` for strategies that achieve full 0-1 range.

## Discovery

DSCI concept tokens (5 tokens, norm ~3.1 each) completely dominate the transformer's attention when present at any non-zero magnitude. This makes naive strength scaling (multiplying token values) effectively binary — the concept is either fully on or off.

## Why Magnitude Scaling Doesn't Work

The transformer uses softmax attention over the conditioning sequence (15 text tokens + 5 concept tokens). Softmax normalizes attention weights relative to each other, so scaling token magnitude doesn't proportionally reduce their attention weight. At any non-zero magnitude, the concept tokens receive roughly the same attention from the model.

**Test results (magnitude scaling):**
- strength=0.4 vs strength=1.0 → `scaled_norm` changes (1.31 vs 3.10) but images nearly identical
- strength=0.0 → concept fully removed (works)

## DFG Interpolation (Current Mechanism)

Instead of scaling token magnitude, we interpolate between text-only and text+concept conditioning tensors:

```
output = text_only + strength * (text_plus_concept - text_only)
```

Where:
- `text_plus_concept` = text conditioning with full-strength concept tokens appended
- `text_only` = text conditioning with zero-padding in concept positions (same sequence length)

This operates on the actual hidden state values, not on attention weights. At strength=0.5, the concept token positions contain 50% of the concept signal, which the attention mechanism sees as a genuinely weaker signal.

## Effective Range

The concept signal is extremely strong relative to text tokens. The useful strength range is compressed:

| Strength | Effect |
|----------|--------|
| 0.0 | No concept — pure text generation |
| 0.01 | Subtle, cinematic influence |
| 0.03 | Moderate concept (default) |
| 0.05 | Strong concept presence |
| 0.06+ | Full concept takeover |
| 1.0 | Maximum injection (same as naive append) |

**Sweet spot: 0.01-0.05** for controlled style transfer that preserves prompt fidelity.

## Independence from KSampler CFG

Strength operates in conditioning space (before the sampler). KSampler cfg operates in velocity/denoising space (during sampling). They are independent:

- **Strength** → controls concept influence on the conditioning signal
- **KSampler cfg** → controls text guidance coherence (keep at 3.5 for Qwen-Image)

Previous approach tried using KSampler cfg as concept_scale (DFG = positive/negative decomposition). This failed because cfg < 1 degrades text coherence, and the concept signal was already baked into the positive pass — KSampler couldn't isolate it.

## Implementation

All nodes (Apply Embedding, DFG, Multi Embedding) use the same mechanism via `apply_embedding()`:

```python
# Build text+concept and text-only at same sequence length
text_plus_concept = cat([cond, tokens], dim=1)
text_only = cat([cond, zeros_like(tokens)], dim=1)

# Interpolate
output = text_only + strength * (text_plus_concept - text_only)
```

## ComfyUI Conditioning Details

Qwen-Image ComfyUI conditioning structure:
- `cond_tensor`: shape `[1, seq_len, 3584]` (float32, CPU)
- `metadata`: contains `pooled_output` only — **no attention mask**
- ComfyUI builds the attention mask internally from sequence length
- Concept tokens ARE seen by the model (confirmed: strength=0 vs strength>0 produces different images)

## Key Takeaway

For DSCI embeddings in ComfyUI, token magnitude is not a useful control lever. DFG interpolation in conditioning space provides concept control with a compressed range (0.01-0.05 sweet spot). However, this compression is a fundamental limitation of all conditioning-space approaches — softmax attention responds to token direction, not magnitude, and the cosine similarity between scaled and full-strength concept tokens is 1.0 at any scale factor. See `strength-scaling-next-gen.md` for model-patch strategies that bypass softmax entirely.

## Experimental Status (2026-04-04)

| Approach | Where It Operates | Result |
|----------|------------------|--------|
| DFG / Linear | Conditioning space | Compressed range 0.01-0.05. Binary above 0.06. |
| SLERP | Conditioning space | Shows some gradation but still near-binary. 0.25 ≈ 1.00. |
| Ortho | Conditioning space | Even strength=0 shows concept. Binary. |
| V-Only (K=0, V*s) | Model patch (attn2_patch) | strength=0 works; any s>0 shows full concept. Patch may not be firing on all layers — needs debug verification. |
| Linear patch | Model patch | Not applying. Under investigation. |

**Root cause:** All conditioning-space methods reduce to magnitude scaling in concept positions. `text_only * (1-s) + text_plus * s` in concept region = `0*(1-s) + tokens*s = tokens*s`. Cosine similarity to full = 1.0 at any s. Softmax doesn't care about magnitude, only direction.
