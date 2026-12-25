# DSCI Embedding Stack

Optional node for mixing multiple DSCI embeddings or setting per-slot strengths.
For one full-strength embedding, you can connect **Load DSCI Embedding** directly
to **DSCI Embedding Guidance**.

Connect one to four embeddings and set `strength_1` through `strength_4`.
Chain **stack** into another Stack node's optional **stack** input for more than
four concepts. Every connected embedding must match the loaded model family.

- **Independent mode (default):** `0` turns a concept off, `0.5` halves its
  prediction effect, `1.0` applies its full effect, and values above `1.0`
  extrapolate.
- **Style blend mode:** strengths are normalized into relative shares (for
  example, `1` and `3` yield 25% / 75%). Use **Custom** `concept_gain` on
  Guidance to fade the whole blend.
