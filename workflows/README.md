# Starter wiring fragments

`one-concept.json` and `two-concept.json` contain the KEF nodes and
SamplerCustomAdvanced with the internal connections already made. They are
**not runnable alone** and deliberately contain placeholder embedding filenames.

1. Open a fragment in a new ComfyUI workflow tab.
2. Copy its nodes into a working native text-to-image workflow for your model.
3. Choose your own embedding file in each Load node.
4. Connect native MODEL and original positive CONDITIONING to Guidance.
5. Connect a RandomNoise output to the advanced sampler's noise input,
   KSamplerSelect to sampler, your model's scheduler SIGMAS to sigmas, and the
   model's native empty latent to latent_image. Use the model's normal sampling
   settings; KEF does not select a scheduler or latent format.
6. Connect the advanced sampler's output to your VAE Decode and Save Image nodes.
7. Keep text_cfg 1, Independent and Auto; leave negative disconnected to start.

The generated JSON uses ComfyUI workflow format 0.4. Extra concepts use separate
Load nodes. Chain Stack nodes for more than four concepts. All selected
embeddings must be compatible with the same MODEL family.

An empty negative prompt still needs a real native text encoding when CFG differs
from 1. Do not connect an empty string or reuse the positive encoding as negative.
