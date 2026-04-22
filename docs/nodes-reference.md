# Kinamix ComfyUI Nodes — Reference

## Nodes

### Load Kinamix Embedding

Load a trained DSCI concept embedding from `models/embeddings/`.

| Input | Type | Description |
|-------|------|-------------|
| embedding_file | COMBO | File picker (`.safetensors`, `.pt`) |
| embedding_file_override | STRING (optional) | Override file name from output lists (API workflows) |

| Output | Type |
|--------|------|
| embedding | KINAMIX_EMBEDDING |

Supports `.safetensors` (recommended) and legacy `.pt` format.

---

### Apply Kinamix Embedding

Inject concept tokens into conditioning with DFG interpolation.

| Input | Type | Default | Range |
|-------|------|---------|-------|
| conditioning | CONDITIONING | — | — |
| embedding | KINAMIX_EMBEDDING | — | — |
| strength | FLOAT | 0.03 | 0.0 - 5.0 (step 0.005) |

| Output | Type |
|--------|------|
| conditioning | CONDITIONING |

Single output — wire to KSampler positive. Use a separate CLIP Encode for KSampler negative.

---

### Kinamix DFG

Decomposed Flow Guidance — apply concept and output both positive and negative conditioning.

| Input | Type | Default | Range |
|-------|------|---------|-------|
| conditioning | CONDITIONING | — | — |
| embedding | KINAMIX_EMBEDDING | — | — |
| strength | FLOAT | 0.03 | 0.0 - 5.0 (step 0.005) |
| negative_conditioning | CONDITIONING (optional) | — | — |

| Output | Type | Description |
|--------|------|-------------|
| positive | CONDITIONING | Text + concept (scaled by strength) |
| negative | CONDITIONING | Custom negative or text-only baseline |

Wire positive → KSampler positive, negative → KSampler negative.
If `negative_conditioning` is not connected, negative output is the original text conditioning.

---

### Kinamix Multi Embedding

Load and blend up to 4 embeddings sequentially with per-embedding strength.

| Input | Type | Default | Range |
|-------|------|---------|-------|
| conditioning | CONDITIONING | — | — |
| embedding_1 | COMBO | — | — |
| strength_1 | FLOAT | 0.03 | 0.0 - 5.0 |
| embedding_2-4 | COMBO (optional) | — | — |
| strength_2-4 | FLOAT (optional) | 0.03 | 0.0 - 5.0 |

| Output | Type |
|--------|------|
| conditioning | CONDITIONING |

Each embedding is applied sequentially — tokens from all embeddings are appended to the conditioning sequence.

---

## Recommended Workflows

### Simple (Apply Embedding)

```
CLIP Encode → Apply Kinamix Embedding (strength=0.03) → KSampler positive
CLIP Encode → KSampler negative
KSampler cfg=3.5
```

### DFG (One Node)

```
Load Embedding → ┐
CLIP Encode ────→ Kinamix DFG (strength=0.03) → positive → KSampler positive
                                                → negative → KSampler negative
KSampler cfg=3.5
```

### DFG with Negative Prompt

```
Load Embedding ──────────→ ┐
CLIP Encode (prompt) ─────→ Kinamix DFG → positive → KSampler positive
CLIP Encode (negative) ───→              → negative → KSampler negative
KSampler cfg=3.5
```

### Apply Embedding Qwen

Primary node for Qwen-Image (Flux 2 Klein) embeddings. Uses noise corruption for smooth concept strength control on MMDiT architectures.

| Input | Type | Default | Range |
|-------|------|---------|-------|
| conditioning | CONDITIONING | — | — |
| embedding | KINAMIX_EMBEDDING | — | — |
| strength | FLOAT | 0.75 | 0.0 - 1.0 (step 0.05) |
| seed | INT | 42 | 0 - 4294967295 |
| curve (optional) | FLOAT | 1.25 | 1.0 - 5.0 (step 0.25) |

| Output | Type |
|--------|------|
| conditioning | CONDITIONING |

Uses directional noise corruption — the only mechanism that produces smooth gradation on MMDiT architectures. Magnitude-only scaling is a no-op due to softmax saturation (see Experiment 16 in research log).

---

### Kinamix CFG-Tri Apply (3-pass)

Experimental two-knob guidance: rewires KSampler's CFG as a 3-way velocity-residual combine, letting `cfg` drive text guidance (against the user's real negative prompt) and `concept_scale` drive concept amplification independently.

```
v = v_uncond + cfg·(v_text − v_uncond) + concept_scale·(v_full − v_text)
```

- `v_uncond` — negative forward (ComfyUI already runs this)
- `v_full` — positive + concept tokens (ComfyUI already runs this; CFG-Tri appends the concept block here)
- `v_text` — positive WITHOUT concept (3rd forward CFG-Tri adds inside the sampler)

| Input | Type | Default | Range |
|-------|------|---------|-------|
| model | MODEL | — | — |
| positive | CONDITIONING | — | — |
| embedding | KINAMIX_EMBEDDING | — | — |
| concept_scale | FLOAT | 3.5 | 0.0 - 10.0 (step 0.1) |

| Output | Type | Description |
|--------|------|-------------|
| model | MODEL | Model with `sampler_cfg_function` patched |
| positive | CONDITIONING | Positive conditioning with concept tokens appended |

**Workflow:**
```
Load Embedding ──────────┐
CLIP Encode (prompt) ───→ Kinamix CFG-Tri Apply → model  → KSampler.model
                                                → positive → KSampler.positive
CLIP Encode (negative) ─────────────────────────────────→ KSampler.negative
KSampler.cfg = text guidance (e.g. 4.0)
Node concept_scale = concept amplification (e.g. 3.5)
```

**Cost:** 3 transformer forwards per denoising step instead of 2 — roughly +50% sampling time.

**Status (2026-04-22):** Mechanism validated on Qwen-Image MMDiT — the sampler hook fires and the math runs end-to-end. However, `concept_scale` on the current α=1-trained embeddings is **phase-discontinuous** rather than a smooth knob: sub-training-magnitude values (cs ≲ 2) look like the baseline, the output snaps into the concept basin around cs≈3.5, and coherence breaks down above ~cs=7. Use as a structured two-axis exploration tool, not a smooth strength slider. See Exp 30 in the research log for the full sweep and Exp 33 for the retrain direction that would unlock smoothness.

---

### Activation Steering Apply

Prepare concept embedding for residual injection into the model's attention output. Must be paired with Activation Steering Patch.

| Input | Type | Default | Range |
|-------|------|---------|-------|
| conditioning | CONDITIONING | — | — |
| embedding | KINAMIX_EMBEDDING | — | — |
| strength | FLOAT | 0.1 | 0.0 - 1.0 (step 0.01) |

| Output | Type |
|--------|------|
| conditioning | CONDITIONING |

### Activation Steering Patch

Patch model to inject concept direction as a residual at every transformer block. Only steers tokens angularly close to concept tokens (proximity gating). Operates on attention OUTPUT, not inputs — bypasses softmax competition entirely.

| Input | Type |
|-------|------|
| model | MODEL |
| conditioning | CONDITIONING (from Activation Steering Apply) |

| Output | Type |
|--------|------|
| model | MODEL |

**Workflow:**
```
Load Embedding → Activation Steering Apply (strength=0.1) ─→ Activation Steering Patch → MODEL → KSampler
                                                              ↑
CLIP Encode → Apply Embedding Qwen (strength=0.75) ─────────→ KSampler positive
                                                              MODEL input ──────────────┘
```

**Key difference:** Apply Embedding Qwen controls concept via noise corruption in conditioning space (proven for short prompts). Activation Steering injects concept inside the model at every block (experimental, targets long-prompt compensation). They can be used together.

---

## Strength Guide

### Apply Embedding / DFG (DFG interpolation — legacy)

| Value | Effect | Use case |
|-------|--------|----------|
| 0.0 | No concept | Baseline comparison |
| 0.01 | Subtle, cinematic | Light style influence |
| 0.03 | Moderate (default) | Balanced concept + prompt |
| 0.05 | Strong | Clear concept presence |
| 0.1+ | Dominant | Concept overrides prompt |
| 1.0 | Maximum | Full token injection |

Sweet spot: **0.01-0.05** for style transfer that preserves prompt fidelity.

### Apply Embedding Qwen (noise corruption)

| Value | Effect | Use case |
|-------|--------|----------|
| 0.0 | No concept | Baseline — tokens skipped entirely |
| 0.25 | Subtle | Just above noise floor (effective ~0.18) |
| 0.50 | Moderate (sweet spot) | Balanced (effective ~0.42) |
| 0.75 | Strong (default) | Clear concept presence (effective ~0.69) |
| 1.00 | Full | Complete concept direction preserved |

Sweet spot: **0.50-0.75** for smooth concept presence that respects the prompt.
