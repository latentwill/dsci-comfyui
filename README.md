# KEF for ComfyUI

KEF provides a shared interface for loading concept embeddings, building a
weighted stack, and planning prediction-space guidance. Existing Kinamix node
class IDs remain available so saved legacy workflows can still load.

**Release status:** this is the artifact-validation and guidance-planning
foundation. The unified native sampler routes for Qwen Image, Krea 2,
FLUX.2 Klein 9B, Z Image, and Anima are pending runtime and image qualification.
The **KEF Embedding Guidance** node exposes the intended `GUIDER` interface but
refuses unqualified routes before denoising. This release does not claim working
unified image generation across those families. Legacy nodes retain their
existing behavior and are not evidence that a unified adapter is qualified.

## Install

Place this repository in `ComfyUI/custom_nodes/kef-comfyui`, install
`requirements.txt` using the Python environment that runs ComfyUI, and restart
ComfyUI. For example, from the ComfyUI directory with that environment active:

```sh
python -m pip install -r custom_nodes/kef-comfyui/requirements.txt
```

Put embedding artifacts in `ComfyUI/models/embeddings`. Refresh ComfyUI's file
list after adding files. A normal Python installation can import the shared
core without ComfyUI; loading a model and sampling require ComfyUI and a
qualified native integration. Installing the Python package alone does not
register custom nodes in ComfyUI.

## Nodes

| Node | Purpose |
| --- | --- |
| Load KEF Embedding | Validate an artifact and return an embedding plus a metadata report. Content hashing invalidates cached loads when the file changes. |
| KEF Embedding Stack | Connect up to four embeddings with individual strengths. Chain an incoming stack to add more slots. |
| KEF Embedding Guidance | Validate the actual MODEL and configuration, then request a qualified native GUIDER for SamplerCustomAdvanced. Pending integrations produce an actionable error. |
| KEF Model & Embedding Info | Inspect model identity, compatibility, gain, weights, and planned prediction branches without sampling. |

For inspection, connect your native MODEL and a stack to **KEF Model &
Embedding Info**. Positive conditioning is optional for this report; when
connected, the node checks its global structure. The report distinguishes
planning from native endpoint verification. A report cannot certify image
quality or GPU/runtime compatibility.

The intended sampling graph is `Load KEF Embedding → KEF Embedding Stack →
KEF Embedding Guidance → SamplerCustomAdvanced`, with native MODEL and positive
conditioning connected to Guidance. Only use that graph after the selected
adapter has been explicitly qualified in a future release.

## Strength and gain

Each concept uses the original prompt in a separate prediction. For negative
prediction `N`, positive text prediction `T`, and full native concept
predictions `Ci`, the shared composition is:

```text
result = N + text_cfg × (T − N) + gain × Σ weight_i × (Ci − T)
```

At `text_cfg = 1`, the negative term cancels. **Independent** mode uses each
slot strength as its effect multiplier. **Style blend** normalizes nonzero
strengths into relative shares; change gain to fade the entire blend. A zero
strength disables that prediction, but the connected artifact still undergoes
compatibility validation. Strength defaults to 1 with fractional steps.

**Auto** gain follows the resolved model/profile policy; **Custom** uses
`concept_gain`. Ordinary CFG profiles use gain equal to text CFG. A special
gain recommendation must belong to an explicitly qualified profile; a
filename does not identify one. The report shows resolved controls and branch
counts. Branch count is not the same as batched model-call count.

CFG-capable profiles need a normal encoded negative (which may be an empty
prompt) whenever text CFG differs from 1. Distilled profiles without negative
guidance require CFG 1 and no negative connection. The node never replaces a
missing negative with the positive prompt.

## Compatibility and current limits

Artifacts must declare a supported schema, family, native injection method,
and required provenance. Matching tensor widths alone do not establish
compatibility. Registered legacy readers can preserve supported native formats;
files missing required metadata need a validated migration/import process.
The loader does not guess a model family from filenames or tensor dimensions.

The native MODEL must provide enough verified configuration/provenance to
resolve its family and any relevant Base/Turbo/distilled distinction. Unknown
or ambiguous identities fail with a diagnostic rather than selecting an
approximate adapter. The node does not load another checkpoint or encoder.

The unified interface is scoped to global text-to-image conditioning. Regional
and scheduled conditioning, edit/reference paths, conflicting sampler guidance
hooks, inline carriers, and experimental deep/K/V hooks are not qualified.
Anima requires a verified post-adapter boundary; appending its bank to raw Qwen
conditioning is not a supported substitute. There is no cross-family tensor
conversion or raw embedding merge.

Failures stop the node and log diagnostic events through Python logging under
`kef.comfyui`. There is no external telemetry. Reports summarize metadata and
hashes rather than dumping tensors or prompt text.

## Legacy workflows and licensing

Existing `Kinamix*` node identifiers and CFG-Tri mappings remain registered.
Those nodes preserve their historical controls, experimental limitations, and
conditioning/model-patch behavior. Unified prediction-space strengths are not
numerically interchangeable with old token-strength sliders. Workflows are
not silently rewritten.

The code is available under the [MIT License](LICENSE). Checkpoints,
embeddings, and other third-party assets keep their own licenses; this project
does not grant rights to those assets. No model weights are bundled.
