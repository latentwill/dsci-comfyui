# DSCI Embedding Guidance

Connect your native **MODEL**, original positive **CONDITIONING**, and either
**Load DSCI Embedding** or **DSCI Embedding Stack** to **stack**. Connect
**guider** to **SamplerCustomAdvanced** (standard `KSampler` does not accept a
`GUIDER`).

The model family and post-encoder injection boundary are detected automatically
from `MODEL` across **Qwen Image**, **Qwen Image 2.1**, **Krea 2**,
**FLUX.2 Klein 9B**, **Z Image**, and **Anima**.

- **text_cfg:** text-versus-negative classifier-free guidance (`g_text`). Values
  other than `1.0` require a negative encoding (an encoded blank prompt works).
- **mix_mode:** `Independent` multiplies each slot directly; `Style blend`
  normalizes slot weights to sum to 1.
- **gain_mode:** `Auto` ties prediction gain to `text_cfg` (`g = c`), applying
  `g = 2` at `CFG 1` only when an embedding trained on Z Image Base is ported
  to Z Image Turbo (direct Turbo embeddings keep `g = 1`). `Custom` uses
  `concept_gain` independently of `text_cfg`.
- **concept_gain:** used only in `Custom` mode (`0` recovers the prompt-only
  baseline structurally).
- **token_strength:** optional input-side anchor interpolation
  `anchor + s * (tokens - anchor)` for all six families. Values in `(0, 1)`
  require an artifact with a saved `anchor`. `0` structurally removes all bank
  rows and runs the native prompt-only path.

Original Qwen Image and Qwen Image 2.1 automatically receive their official
dynamic-shifted `0.02`-terminal sigma schedule when given a full
`BasicScheduler/simple` grid. Original Qwen Image above CFG 1 also applies
native per-packed-token velocity norm rescaling.
