# Load KEF Embedding

Choose a KEF `.safetensors` or supported legacy `.pt` file in
`ComfyUI/models/embeddings`. Use a separate Load node for each concept.
Connect **embedding** to a slot on **KEF Embedding Stack**.

If the list is empty, copy an embedding into that folder and refresh the node
definitions or restart ComfyUI. Ordinary textual-inversion files and LoRAs are
not KEF artifacts. The file must target the model family used in your workflow.

Files are checked for valid metadata, tensor shape, finite values and safe
serialization. Replacing a file at the same path invalidates the cached load.
**metadata_report** describes the file without displaying its tensors.

Historical Qwen DSCI files without family metadata need the one-time
`python -m kef_guidance.import_qwen SOURCE OUTPUT.safetensors` import, run from
this custom node's directory using ComfyUI's Python. Use this only when you know
the source was trained for Qwen Image; it does not convert other models' embeddings.

Qwen Image 2.1 has a separate native DSCI reader for
`kef.qwen-image-2.1.dsci.v1` artifacts. Load the 8,000-step `.safetensors`
directly; the historical Qwen importer is only for older, 3,584-wide
Qwen Image embeddings and cannot convert Qwen Image 2.1 files.
