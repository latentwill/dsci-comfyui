# Strength Mechanism — DFG Interpolation

**Date:** 2026-04-03
**Status:** Validated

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

For DSCI embeddings in ComfyUI, token magnitude is not a useful control lever. DFG interpolation in conditioning space provides smooth, continuous concept control with a compressed but usable range (0.01-0.05 sweet spot).
