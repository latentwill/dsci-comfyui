# DSCI Framework — Model Compatibility Research
**Kinamix Labs | April 2026**

This document maps the DSCI (style-vector) framework and ComfyUI node architecture against the current landscape of open-weight image generation models. The goal: identify what is portable as-is, what needs a new injection path, and what requires a separate training pipeline.

---

## The Core Portability Question

DSCI vectors operate at the **text conditioning layer** — they modify or extend the embedding that gets passed into the denoiser. Portability across models therefore depends on two independent variables:

1. **Text encoder family** — is the embedding space compatible? Can vectors trained on model A meaningfully transfer to model B?
2. **Conditioning injection mechanism** — does the denoiser consume text conditioning via cross-attention, concatenated single-stream, or modulation? This determines *where* the DSCI node hooks in.

These two axes produce the compatibility matrix below.

---

## Architecture Reference Table

| Model | Params | Text Encoder | Encoder Family | Conditioning Mechanism | DiT Type | ComfyUI Support | DSCI Tier |
|---|---|---|---|---|---|---|---|
| **Flux 2 Klein 9B** | 9B flow + 8B enc | Qwen3-8B | Qwen3 | Dual-stream → merge | MMDiT | ✅ Native | **Tier 1** |
| **Flux 2 Klein 4B** | 4B flow + 4B enc | Qwen3-4B | Qwen3 | Dual-stream → merge | MMDiT | ✅ Native | **Tier 1** |
| **Z-Image / Turbo** | 6B | Qwen3-4B | Qwen3 | Single-stream concat + modulation | S3-DiT | ✅ Native + custom nodes | **Tier 2** |
| **Qwen-Image** | 20B | Qwen2.5-VL-7B | Qwen2.5 | Dual-stream | MMDiT | ✅ Native | **Tier 1** |
| **Wan 2.2 / 2.7** | 14B | UMT5-XXL (5.68B) | T5 family | Cross-attention per block | Flow DiT | ✅ Native (2.2) / Pending (2.7) | **Tier 3** |
| **HiDream-I1** | 17B | 4× encoders (LLaMA-3.1-8B, CLIP-L, CLIP-G, T5-XXL) | Mixed | Dual+single stream hybrid + MoE routing | DiT/MoE hybrid | ✅ Native | **Tier 3** |
| **Chroma 1 (HD/Radiance)** | 8.9B | T5-XXL | T5 family | FLUX-derived dual-stream | MMDiT (pruned) | ✅ Native (0.3.60+) | **Tier 3** |
| **Ovis-Image** | 7B | Qwen2.5-VL integrated | Qwen2.5 | Single-stream autoregressive-style | Hybrid AR+DiT | ✅ Native | **Tier 2** |
| **LongCat-Image** | 6B | VLM encoder (bilingual) | Proprietary | DiT hybrid | DiT/VLM hybrid | ✅ Native (Mar 2026) | **Tier 2** |
| **HunyuanImage 3.0** | 80B total / 13B active | Internal multimodal | Proprietary | MoE + Transfusion (AR unified) | AR+DiT MoE | ✅ Custom nodes | **Tier 4** |
| **GLM-Image** | 9B AR + 7B DiT | GLM-4-9B | GLM family | AR-generated tokens → diffusion decoder | AR+DiT hybrid | ⚠️ Partial | **Tier 4** |
| **SD 3.5 Large** | ~8B | CLIP-L + CLIP-G + T5-XXL | T5 + CLIP | Triple-encoder MMDiT | MMDiT | ✅ Native | **Tier 3** |

---

## DSCI Tier Definitions

### Tier 1 — Direct Port
**Same encoder family, same dual-stream injection point.**

Vectors trained for Qwen-Image transfer cleanly to Flux 2 Klein (both use Qwen3 family encoders). The conditioning pipeline is structurally identical — separate text and image streams through double_blocks, merged in single_blocks. The only variable is **embedding dimension** (Klein 9B outputs `[batch, 512, 12288]` vs Klein 4B `[batch, 512, 7680]`), so a lightweight projection layer handles cross-variant compatibility.

**Node modification needed:** Dimension-aware embedding projection (not a new node, just a config parameter).

Models: `Flux 2 Klein 9B`, `Flux 2 Klein 4B`, `Qwen-Image`

---

### Tier 2 — Same Encoder Family, Different Injection Point
**Compatible embedding space, but the denoiser consumes it differently.**

Z-Image and Ovis-Image both use Qwen3/Qwen2.5 encoders, meaning vectors trained on Flux 2 Klein *could* transfer meaningfully — the semantic space is shared. However, Z-Image's S3-DiT concatenates text, visual semantic tokens, and VAE tokens into **one unified sequence** and injects conditioning via scale/gate modulation (low-rank, layer-specific up-projections). There is no cross-attention injection point like in dual-stream models.

This means:
- Vector *content* can transfer (same encoder)
- The DSCI node needs a **different hook** — modulation parameter injection rather than cross-attention conditioning modification
- LongCat-Image has a proprietary VLM encoder, so embedding transfer from Qwen models is uncertain without further testing

**Node modification needed:** Separate `inject_modulation()` code path alongside the existing `inject_conditioning()` path. UI stays identical; model-type detection dispatches internally.

Models: `Z-Image`, `Ovis-Image`, `LongCat-Image`

---

### Tier 3 — Different Encoder Family, Compatible Mechanism
**Different embedding space, but the conditioning injection mechanism is familiar (cross-attention or dual-stream).**

Wan (UMT5-XXL), HiDream (T5-XXL + CLIP), Chroma (T5-XXL), and SD 3.5 (T5 + CLIP) all use T5-family or CLIP encoders. These are **not compatible embedding spaces** with Qwen3 — vectors trained on Klein/Z-Image will not transfer. Each model requires its own DSCI training run using the appropriate encoder.

However, the injection mechanism for Wan and SD3.5/Chroma (cross-attention per block, or dual-stream) is structurally comparable to what DSCI already does. HiDream's four-encoder setup is more complex but well-understood.

**Node modification needed:** Encoder-family selector (T5 vs Qwen3 vs CLIP), with corresponding tokenization and projection. This is a training pipeline concern more than a node architecture concern — the node UI stays the same.

Models: `Wan 2.2/2.7`, `HiDream-I1`, `Chroma 1`, `SD 3.5 Large`

---

### Tier 4 — Fundamentally Different Architecture
**Autoregressive or MoE-hybrid models that don't use a conventional diffusion conditioning pipeline.**

HunyuanImage 3.0 (80B MoE, Transfusion AR+diffusion) and GLM-Image (autoregressive token generation feeding a separate diffusion decoder) have architectures where the concept of "injecting a style vector into the text conditioning" doesn't map directly. HunyuanImage generates tokens autoregressively — there's no discrete cross-attention hook to DSCI into. GLM-Image's AR stage produces visual tokens that then feed a DiT decoder, so a DSCI intervention would need to happen either in the AR generation stage or as a conditioning bias on the DiT decoder — both requiring significant research.

**Recommendation:** Deprioritize. Watch for community reverse-engineering of conditioning interfaces. Revisit when composability patterns become clearer.

Models: `HunyuanImage 3.0`, `GLM-Image`

---

## Node Architecture Recommendation

Rather than building separate nodes per model, the DSCI node should be **model-architecture-aware with internal dispatch**. Three code paths cover Tiers 1–3:

```
DSCINode
├── detect_model_arch(checkpoint) → arch_type
│
├── arch_type == "dual_stream_qwen"     → inject_conditioning()   [Tier 1]
├── arch_type == "single_stream_qwen"   → inject_modulation()     [Tier 2]
└── arch_type == "cross_attn_t5"        → inject_cross_attn()     [Tier 3]
```

The user-facing node interface is identical across all three paths. Model type can be auto-detected from checkpoint metadata, or set manually via a dropdown for edge cases.

---

## Embedding Transfer Matrix

Can a vector trained on Model A be used on Model B without retraining?

| | Flux 2 Klein | Z-Image | Qwen-Image | Wan 2.x | HiDream | Chroma |
|---|---|---|---|---|---|---|
| **Flux 2 Klein** | ✅ Direct | ✅ w/ projection | ✅ w/ projection | ❌ | ❌ | ❌ |
| **Z-Image** | ✅ w/ projection | ✅ Direct | ✅ w/ projection | ❌ | ❌ | ❌ |
| **Qwen-Image** | ✅ w/ projection | ✅ w/ projection | ✅ Direct | ❌ | ❌ | ❌ |
| **Wan 2.x** | ❌ | ❌ | ❌ | ✅ Direct | ⚠️ Partial (T5 overlap) | ✅ w/ projection |
| **HiDream** | ❌ | ❌ | ❌ | ⚠️ Partial | ✅ Direct | ⚠️ Partial |
| **Chroma** | ❌ | ❌ | ❌ | ✅ w/ projection | ⚠️ Partial | ✅ Direct |

**Key:** ✅ = transfer viable | ✅ w/ projection = same encoder family, dimension mismatch only | ⚠️ Partial = shared encoder components but different training regimes | ❌ = incompatible embedding spaces

---

## LoRA Composability

musubi-tuner (kohya) supports LoRA training across: `Flux 2 Dev/Klein`, `Z-Image`, `Wan 2.1/2.2`, `Qwen-Image`, `HunyuanVideo`. This means multi-embedding + LoRA stacking is viable for Tier 1/2 models today. Z-Image LoRAs require `convert_lora.py` for ComfyUI compatibility (not the older `convert_z_image_lora_to_comfy.py`).

The `comfyUI-Realtime-Lora` node (`shootthesound`) already supports simultaneous LoRA training/editing for Z-Image, Flux Klein, SDXL, Flux, WAN 2.2, and SD 1.5 — confirming the LoRA composability path is well-trodden for these targets.

---

## fp8 / Quantized Model Compatibility

All Tier 1/2 targets have published fp8 and/or GGUF variants with confirmed ComfyUI support. Klein 9B ships with `qwen_3_8b_fp8mixed.safetensors`. Z-Image-Turbo fits in 16GB VRAM. DSCI vectors are encoder-side (pre-denoiser), so quantization of the denoiser backbone should not affect vector behavior — only quantizing the text encoder itself would matter, and that's already tested in the Klein fp8 pipeline.

---

## Recommended Implementation Sequence

1. **Flux 2 Klein 9B** — near-zero friction, same Qwen3 encoder. Validate DSCI vectors transfer from Qwen-Image. Add dimension projection config.
2. **Z-Image** — same encoder family, different injection. Implement `inject_modulation()` code path. Test multi-embedding + LoRA composability.
3. **Wan 2.2 / 2.7** — new T5 training pipeline. Implement once 2.7 weights are open (est. mid-Q2 2026). Add T5 encoder path to node.
4. **HiDream-I1** — four encoders adds complexity but the dual+single stream architecture is familiar. Lower priority than Wan.
5. **Chroma** — T5 only, FLUX-derived, straightforward once T5 path exists. Piggybacks on Wan work.
6. **Tier 4 (HunyuanImage 3.0, GLM-Image)** — research only. No implementation target until conditioning interfaces are better understood.

---

## Watch List (models not yet assessed)

- **FLUX.2 Dev (32B)** — uses Mistral-Small-3.2-24B as text encoder; training support in musubi-tuner is incomplete as of early 2026. Different encoder family from Klein. Revisit when training pipeline matures.
- **Wan 2.7 Image** — just launched April 1, 2026. Open weights expected mid-Q2. Architecture inherits from Wan 2.2 (UMT5-XXL) with a redesigned VAE (24-channel depth) and upgraded T5-XXL encoder. Same Tier 3 classification.
- **FLUX.2 Kontext** — image editing variant; conditioning architecture may differ from generation-only models. Needs investigation.

---

*Last updated: April 3, 2026. Research based on public model cards, GitHub repositories, ComfyUI official docs, and musubi-tuner training reports.*
