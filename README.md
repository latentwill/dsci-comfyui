# DSCI for ComfyUI

Direct Semantic Context Injection (DSCI) nodes for **Qwen Image, Qwen Image 2.1,
Krea 2, FLUX.2 Klein 9B, Z Image, and Anima**. Load one or more concept
embeddings, mix or scale them in prediction space, and connect the resulting
`GUIDER` to ComfyUI's `SamplerCustomAdvanced`. Model detection and conditioning
injection happen automatically.

## Install

From your ComfyUI directory:

```sh
git clone https://github.com/latentwill/dsci-comfyui.git custom_nodes/dsci-comfyui
python -m pip install -r custom_nodes/dsci-comfyui/requirements.txt
```

For Windows portable, run from `ComfyUI_windows_portable`:

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\dsci-comfyui\requirements.txt
```

Restart ComfyUI and refresh your browser tab. The three nodes appear under
**DSCI**: **Load DSCI Embedding**, **DSCI Embedding Stack**, and
**DSCI Embedding Guidance**. Place `.safetensors` (or safe `.pt`) embedding
files in `ComfyUI/models/embeddings`.

## Quick Start

Start from a working native text-to-image workflow for your model:

1. Add **Load DSCI Embedding** and select an embedding for that model family.
2. Connect **embedding** directly to Guidance's **stack** input (or use **DSCI Embedding Stack** to mix multiple embeddings).
3. Connect your native **MODEL** and original positive **CONDITIONING** to **DSCI Embedding Guidance**.
4. Connect **guider** to **SamplerCustomAdvanced** alongside your workflow's noise, sampler, sigmas, and latent nodes.

```mermaid
flowchart LR
    A[Load DSCI Embedding] --> G[DSCI Embedding Guidance]
    M[Native MODEL] --> G
    P[Original positive CONDITIONING] --> G
    G --> C[SamplerCustomAdvanced]
    N[Native noise, sampler, sigmas, latent] --> C
    C --> V[VAE Decode → Save Image]
```

Starter fragments: [`workflows/one-concept.json`](workflows/one-concept.json),
[`workflows/two-concept.json`](workflows/two-concept.json), and the complete
Qwen Image 2.1 graph [`workflows/qwen-image-2.1.json`](workflows/qwen-image-2.1.json)
([API JSON](workflows/qwen-image-2.1-api.json)). See [`workflows/README.md`](workflows/README.md).

## Guidance Equation

For negative prediction `N`, prompt-only prediction `T`, concept predictions
`Ci`, text CFG `c`, concept gain `g`, and resolved slot weights `wi`:

```text
P = N + c * (T - N) + g * sum(wi * (Ci - T))
```

- **Auto mode** ties `g = c` across all models and direct-trained embeddings.
  When an embedding trained on **Z Image Base** is loaded onto **Z Image Turbo**,
  Auto applies a `2×` transfer gain (`g = 2` at `CFG = 1`). With one full-weight
  embedding (`w1 = 1`) and `g = c`, the prompt-only term `T` cancels out, so Auto
  adds **zero extra denoiser calls** per step.
- **Custom mode** sets `g = concept_gain`. Setting `g = 0` or `token_strength = 0`
  structurally removes the bank rows and recovers the exact prompt-only path.
- **Independent vs. Style blend:** Independent multiplies each slot strength
  directly. Style blend normalizes slot strengths to sum to 1 (e.g., `1` and `3`
  give 25% / 75%). Duplicate files share a single prediction branch; exact-zero
  branches are skipped.
- **Input-side `token_strength`:** optionally interpolates
  `anchor + s * (tokens - anchor)` in FP32 before casting to conditioning dtype
  for any anchored artifact across all six families.

## Supported Models & Paper Recipes

Recipes matching Appendix H of *Beyond Words: Direct Semantic Context Injection
for Modern Image Models* (`latentwill.com/dsci`):

| Model | Doorway | Steps | CFG / Gain | Sampler / Schedule |
| --- | --- | ---: | --- | --- |
| Qwen Image (BF16) | `(N, 3584)` pre-norm append | 50 | 4 / Auto | Euler / native dynamic (auto-corrected) |
| Qwen Image 2.1 (BF16) | `(N, 4096)` pre-`txt_in` append | 40 | 1.5 / Auto, `token_strength=0.5` | Euler / native simple (auto-corrected) |
| Krea 2 RAW (BF16) | `(N, 12, 2560)` pre-fusion append | 28 | 5.5 / Auto | Euler / native RAW (`μ=0.90625`) |
| Krea 2 Turbo (BF16) | `(N, 12, 2560)` pre-fusion append | 8 | 1 / Auto | Euler / simple (`μ=1.15`) |
| FLUX.2 Klein 9B Base | `(N, 12288)` pre-projection append (keeps 512 pad) | 50 | 4 / Auto | Euler / `Flux2Scheduler` |
| Z Image Base (BF16) | `(N, 2560)` pre-`cap_embedder` append | 30 | 5 / Auto | Euler / simple (shift 6) |
| Z Image Turbo (BF16) | `(N, 2560)` pre-`cap_embedder` append | 8 | 1 / Auto (1 direct; 2 from Base) | `res_multistep` / simple (shift 3) |
| Anima Base | `(N, 1024)` post-adapter append (keeps 512 pad) | 35 | 4 / Auto | Euler / simple (shift 3) |

**Cross-checkpoint transfers within a family** (for example, loading a Krea 2
RAW bank on Krea 2 Turbo, or a Z Image Base bank on Z Image Turbo) work out of
the box without manual authorization fields. Any `model_id`, `variant`, or
revision difference is recorded as an informational warning in
`diagnostic_report`.

**Original Qwen Image & Qwen Image 2.1 automatic corrections:**
When connected to `BasicScheduler/simple` (denoise `1.0`, `>= 2` steps), Guidance
automatically applies the official dynamic-shifted `0.02`-terminal sigma grid
for both Qwen families. Above CFG `1.0`, Original Qwen Image also applies
native per-packed-token (`2×2 × 16`) velocity norm rescaling. Use untiled
`VAEDecode` with `--bf16-vae` for Qwen Image 2.1 to avoid tiled-decode streaks.

## Artifact Compatibility

All `dsci-*` and legacy `kef-*` safetensors formats load cleanly, including
exports from [`dsci-training`](https://github.com/latentwill/dsci-training)
(auxiliary `dsci_training.*` / `kef_training.*` metadata tensors are ignored
automatically). Legacy `.pt` files are loaded strictly with `weights_only=True`.
See [`docs/artifacts.md`](docs/artifacts.md).

## Legacy Workflow Compatibility

Older workflows saved with `KEFLoadEmbedding`, `KEFEmbeddingStack`, and
`KEFEmbeddingGuidance` continue to load via deprecated aliases under
**DSCI/Legacy**, and the Python package keeps a `kef_guidance` compatibility
shim re-exporting `dsci_guidance`.

## Development

```sh
python -m pip install '.[test]'
python -m ruff check __init__.py nodes.py dsci_guidance kef_guidance tests
python -m ruff format --check __init__.py nodes.py dsci_guidance kef_guidance tests
python -m pytest -q
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/integration -q
python -m build
```

See [`docs/validation.md`](docs/validation.md).

## License

Apache License 2.0 — see [`LICENSE`](LICENSE). Model weights and embeddings
carry their own licenses.
