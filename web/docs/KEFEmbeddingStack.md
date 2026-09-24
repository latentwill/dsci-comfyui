# KEF Embedding Stack

Connect one to four **Load KEF Embedding** outputs. Set the matching
`strength_1` through `strength_4` controls. Leave unused slots disconnected.
Connect **stack** to **KEF Embedding Guidance**.

For more than four concepts, connect this stack to another Stack node's optional
**stack** input. Every connected embedding must match the model family,
including embeddings with strength zero.

In the Guidance node's default **Independent** mode, 0 disables a concept,
0.5 gives half its prediction effect, 1 gives its full effect, and values above
1 amplify it. Each concept uses the original prompt in a separate prediction.

In **Style blend** mode, strengths are relative shares: 1 and 3 produce a
25% / 75% blend. Scaling all strengths together preserves those shares. Use
**Custom** concept gain on Guidance to fade the whole blend.

These controls scale predictions, not stored tensors. Old token-strength
settings are not numerically interchangeable with these strengths.
