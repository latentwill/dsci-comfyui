# Starter workflows

`one-concept.json` and `two-concept.json` are wiring fragments containing the
DSCI nodes and `SamplerCustomAdvanced` with placeholder embedding filenames.

1. Open a fragment in a new ComfyUI workflow tab.
2. Copy its nodes into a working native text-to-image workflow for your model.
3. Choose an embedding file in each **Load DSCI Embedding** node.
4. Connect native `MODEL` and original positive `CONDITIONING` to Guidance.
5. Connect `RandomNoise`, `KSamplerSelect`, your model's `SIGMAS`, and the
   native empty `LATENT` to `SamplerCustomAdvanced`, then `VAEDecode` → `SaveImage`.

For a single embedding, connect **Load DSCI Embedding** directly to Guidance's
**stack** input. Use **DSCI Embedding Stack** for multiple embeddings or
per-slot strengths.

## Complete Qwen Image 2.1 workflow

Open `qwen-image-2.1.json` (or import `qwen-image-2.1-api.json`). Select your
installed **Qwen Image 2.1 Base BF16** transformer, **Qwen3-VL 8B BF16** encoder,
and **Qwen Image 2.1 VAE**, plus your embedding file in **Load DSCI Embedding**.

- `BasicScheduler/simple` (40 steps, denoise `1.0`) is automatically corrected
  by Guidance to the official dynamic-shifted `0.02`-terminal grid.
- Defaults: Euler, `1024×1024`, `text_cfg=1.5`, `Independent`, `Auto`,
  `token_strength=0.5`, single-space blank negative prompt, fixed seed `73`.
- Set `token_strength=0.0` for the native prompt-only control.
- Use untiled `VAEDecode` with `--bf16-vae`.

Older workflows referencing `KEFLoadEmbedding`, `KEFEmbeddingStack`, and
`KEFEmbeddingGuidance` continue to load via deprecated compatibility aliases
under **DSCI/Legacy**.
