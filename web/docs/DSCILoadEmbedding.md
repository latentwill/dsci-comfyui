# Load DSCI Embedding

Select a DSCI `.safetensors` or legacy `.pt` file placed in
`ComfyUI/models/embeddings`. Use a separate Load node for each concept.

- For one concept, connect **embedding** directly to Guidance's **stack** input.
- For multiple concepts or per-slot weights, connect it to **DSCI Embedding Stack**.

Files are checked for valid metadata, tensor shape, finite values, and safe
serialization (`weights_only=True` for `.pt`). Replacing a file at the same path
invalidates ComfyUI's cache via its SHA-256 content hash.

All six paper model families are supported automatically:
Qwen Image, Qwen Image 2.1, Krea 2, FLUX.2 Klein 9B, Z Image, and Anima.
Both current `dsci-*` and legacy `kef-*` artifact formats load directly.
