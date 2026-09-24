# KEF for ComfyUI

Use one set of nodes for **Qwen Image, Qwen Image 2.1, Krea 2, FLUX.2
Klein 9B, Z Image and Anima**. Load one or several KEF concept embeddings,
give each a strength, and connect the resulting guider to ComfyUI's advanced
sampler. Model-family selection and embedding injection are automatic.

**Status: experimental runtime implementation.** The adapters are tested with
real ComfyUI sampling and conditioning code on CPU using small deterministic
denoisers. Production checkpoints and GPU image quality have **not** been
qualified. See [validation and known limits](docs/validation.md).

## Install

Use a current ComfyUI installation with native support for your chosen model.
Development was checked against ComfyUI 0.35.0, commit
`7193f5627f036701e5efc23beaea20fa37ceaadd`, for the original five families.
Qwen Image 2.1 requires a newer ComfyUI with native `QwenImage21` and its
Qwen3-VL 8B encoder; version 0.35.0 does not include that architecture.

From your ComfyUI directory:

```sh
git clone https://github.com/latentwill/kef-comfyui.git custom_nodes/kef-comfyui
python -m pip install -r custom_nodes/kef-comfyui/requirements.txt
```

Use the **Python environment that runs ComfyUI**, not an unrelated system Python.
For Windows portable, run this from `ComfyUI_windows_portable` after cloning into
`ComfyUI/custom_nodes/kef-comfyui`:

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\kef-comfyui\requirements.txt
```

Restart ComfyUI, then reload its browser tab. Find the four nodes under
**KEF → Embeddings**, or search for “KEF”. No training repositories, separate
family node packs, or additional models are installed by these nodes.

Put your KEF files in `ComfyUI/models/embeddings` (subfolders and ComfyUI's extra
embedding paths work). Refresh node definitions or restart after adding files.
A Python package installation exposes the core library; it does not register
custom nodes. Install the repository in `custom_nodes` for the ComfyUI interface.

## First image

Start with a working **native text-to-image workflow** for your model, including
its matching text encoder, VAE, latent format and sampling settings.

1. Add **Load KEF Embedding** and select an embedding trained for that model family.
2. Connect its **embedding** output to **embedding_1** on **KEF Embedding Stack**.
   Leave `strength_1` at **1**.
3. Connect the stack to **KEF Embedding Guidance**. Connect your native **MODEL**
   and original positive text **CONDITIONING** to Guidance.
4. Keep **text_cfg = 1**, **Independent**, **Auto**. Leave negative disconnected.
5. Connect **guider** to **SamplerCustomAdvanced**. Supply that sampler's noise,
   sampler, sigmas and latent inputs from your native workflow, then decode/save
   its latent output as usual. A regular KSampler cannot accept a GUIDER.

```mermaid
flowchart LR
    A[Load KEF Embedding A] --> S[KEF Embedding Stack]
    B[Load KEF Embedding B — optional] --> S
    S --> G[KEF Embedding Guidance]
    M[Native MODEL] --> G
    P[Original positive CONDITIONING] --> G
    G --> C[SamplerCustomAdvanced]
    N[Native noise, sampler, sigmas, latent] --> C
    C --> V[VAE Decode → Save Image]
```

[One-concept starter](workflows/one-concept.json) and
[two-concept starter](workflows/two-concept.json) are **wiring fragments**, not
complete generation workflows. Open one in ComfyUI and copy its nodes into your
working workflow. Select real embedding files and connect the unconnected native
inputs. See [workflow instructions](workflows/README.md).

To check setup without sampling, connect MODEL, stack and positive conditioning
to **KEF Model & Embedding Info** and run it. Its report appears on the node and
as a STRING output. Match its controls to Guidance to inspect the same plan.

**Changing models:** KEF settings and graph wiring can stay the same with these
defaults. Change to the corresponding model, encoder, VAE and compatible KEF
artifacts in your native workflow. An embedding trained for one family cannot be
reused with another. KEF does not choose checkpoints, encoders, steps or schedulers.

## Multiple embeddings and strength

Use a separate Load node for each concept, and connect up to four to one Stack.
For more, chain its stack output into another Stack node's optional **stack**
input. Unconnected slots are ignored. Every connected artifact is validated,
including zero-strength slots. An empty/all-zero stack gives text-only guidance.

| Control | Meaning |
| --- | --- |
| Slot strength, Independent mode | 0 disables the concept; 0.5 halves its prediction effect; 1 is its full endpoint effect; above 1 amplifies it. |
| Slot strength, Style blend mode | Relative share. Strengths 1 and 3 mean 25% / 75%. Scaling both together does not fade the blend. |
| text_cfg | Text-versus-negative guidance. Start at 1. Other values need negative conditioning and a CFG-capable checkpoint. |
| Auto gain | Sets concept gain equal to text_cfg. Default CFG 1 therefore gives gain 1. |
| Custom concept_gain | Scales the overall concept effect. Set gain_mode to Custom to use it; 0 gives text-only guidance. |

For example, use strengths **0.7** and **0.3** in Independent mode to combine two
concept effects. In Style blend, use **1** and **1** for equal shares, then
Custom gain **0.5** to fade the whole blend.

Each concept receives the **original prompt in a separate prediction**. Tokens
are applied at full strength at their native boundary; strength scales the
resulting prediction difference. Banks are not concatenated together or merged.
Old token-strength/DFG controls do not have a one-to-one numerical mapping.

For negative prediction `N`, original text prediction `T`, full concept
predictions `Ci`, text CFG `c`, concept gain `g`, and resolved weights `wi`:

```text
result = N + c × (T − N) + g × Σ wi × (Ci − T)
```

At CFG 1, this simplifies to `T + g × Σ wi × (Ci − T)`; no negative prediction
runs. One concept at strength 1 and Auto gain uses ordinary full-endpoint CFG.
Zero coefficients are skipped, repeated files share a prediction, and compatible
branches can be batched by ComfyUI. More distinct concepts usually cost more
compute. The report counts prediction branches, not GPU calls.

## Files and model support

| Family | Accepted artifact formats | Native endpoint |
| --- | --- | --- |
| Qwen Image | Common KEF schema; legacy DSCI with explicit Qwen family/encoder provenance | Append 3,584-wide tokens before text normalization/projection; extend attention masks. |
| Qwen Image 2.1 | `kef.qwen-image-2.1.dsci.v1`; common schema with explicit 2.1 family | Append 4,096-wide Qwen3-VL tokens after the encoder and before `txt_in`; extend an existing attention mask. |
| Krea 2 | `kef-krea2-layerwise-v1`; common schema | Pack each 12 × 2,560 token and append before text fusion. |
| FLUX.2 Klein 9B | `kef-flux2-dsci-v1`, backend `klein-base-9b` or `klein-9b`; common schema | Preserve native 512-token padding, append 12,288-wide tokens, let ComfyUI generate continuing text position IDs. |
| Z Image | `kef-z-image-dsci-v2`; separate-carrier append `kef-zimage-research-v1` (R2-B); common schema | Append 2,560-wide tokens before caption projection/refinement. |
| Anima | Append `kef-anima-post-adapter-v1`; common schema | Let ComfyUI adapt original Qwen text, then append 1,024-wide tokens while preserving native padding. |

Only the registered **append** methods are supported. Klein 4B/Dev, Z Image pixel
space, inline/contextual embeddings, deep/K/V hooks, and Anima padding replacement
are rejected. Ordinary textual-inversion files and LoRAs are not KEF artifacts.

Files are `.safetensors` or supported legacy `.pt` dictionaries. PyTorch reads
use `weights_only=True`; dependencies require PyTorch 2.6 or newer. Files have a
512 MiB size limit. No unsafe-pickle fallback is enabled. The common schema and
legacy import rules are documented in [artifact formats](docs/artifacts.md).

### Qwen Image 2.1: testing the 8,000-step embedding

Use `runs/four-token-8000-lr1e4/step-008000.safetensors` from the separate
`kef-qwen-2-1` training repository; copy it into `ComfyUI/models/embeddings`.
It contains four FP32 4,096-wide tokens and an anchor. Do **not** use
`kef_guidance.import_qwen`: that importer only annotates older Qwen Image
3,584-wide files. The native 2.1 reader checks the trained pre-`txt_in` route,
the model revision, and the frozen text-encoder pipeline identity recorded in
the artifact. ComfyUI detects the model architecture, but standard loaders do
not prove that the loaded model and encoder match the training revisions.

Start with [ComfyUI's Qwen Image 2.1 text-to-image workflow](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_qwen_image_2_1_t2i.json)
and its Qwen3-VL 8B encoder and matching VAE. Replace its ordinary sampling
path with **KEF Embedding Guidance → SamplerCustomAdvanced** as above; keep
its native model, positive text encoding, noise, sigmas and latent. Choose the
8,000-step file in Load, connect a single Stack slot at strength 1, and use
Independent / Auto. For a ComfyUI baseline use 1024 × 1024, Euler/simple,
25 sampling steps, text_cfg 1 and no negative. For comparison with the training
project's fixed-seed visual renders, use 1024 × 1024, 40 sampling steps, text_cfg
3, and an **encoded empty negative prompt**; Auto then gives the full concept
endpoint at CFG 3. Keep the same seed and sampler on text-only and concept
branches. Different Diffusers and ComfyUI schedulers are not pixel-identical.
The 8,000 *training* steps are not the number of sampling steps.
For this Qwen 2.1 export, use slot strength 1 for the native full endpoint.
The trainer defines token-space strength only on [0, 1]; KEF's slot strengths
scale prediction differences, not tokens, and values above 1 are unqualified
extrapolation.

The training project's three-prompt comparison
(`kef-qwen-2-1/research/results/2026-09-23-three-checkpoint-strength-cfg-sweeps.md`)
reported duplicated/overlaid subjects for this 8,000-step LR 1e-4 artifact;
CFG 3 was preferred in its earlier strength/CFG sweep. Neither result qualifies
ComfyUI GPU output or makes CFG 3 a universal default. This adapter supports
text-to-image only; 2.1 edit/reference images and image slots are not supported.

### Historical Qwen files without family metadata

Some Qwen training exports record only `method=dsci`, width and token position.
The loader cannot establish their family from that information alone. **If you
know a file was trained for Qwen Image**, run this once from
`ComfyUI/custom_nodes/kef-comfyui`, using ComfyUI's Python:

```sh
python -m kef_guidance.import_qwen /path/to/old.safetensors /path/to/new-kef.safetensors
```

This preserves learned tokens and records your explicit Qwen provenance
declaration and the original file hash. It never overwrites the source or an
existing destination. It does not convert another family's embedding to Qwen.
Copy the new file into `models/embeddings` and use the normal Load node.

## Detection, negatives and limitations

Routing uses the MODEL's detected `model_config.unet_config`, not its filename or
the embedding width. Standard loaders often do not identify Base/Turbo/distilled
variants that share an architecture. In that case the report says **unknown** and
the adapter uses the common endpoint with no special gain recommendation.

Keep CFG 1 and leave negative disconnected for distilled/Turbo checkpoints. A
loader-declared distilled profile rejects negative guidance. On other profiles,
CFG other than 1 requires an encoded negative (an empty prompt is fine). A
negative connected at CFG 1 is validated but has no effect. Missing negatives are
never replaced with the positive prompt.

Shape, family and method checks do not prove checkpoint/encoder provenance.
When the loader supplies identity/revision metadata, known mismatches with the
artifact are fatal. Missing identities remain explicitly **unverified**. This is
particularly relevant to Anima's frozen adapter and same-shape model revisions.

This version supports one global text-to-image conditioning entry. Regional,
scheduled, ControlNet, edit/reference paths and competing CFG hooks are rejected.
Weight-only LoRA patches retain the normal ModelPatcher lifecycle; quality of
LoRA/KEF combinations is untested. Do not apply a separate KEF node upstream—the
positive input should be the original text encoding.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| No KEF nodes | Check repository location and Python environment, restart ComfyUI and reload the browser. Read the startup import error. |
| No embeddings found | Put KEF files in `models/embeddings`, then refresh definitions/restart. macOS `._` sidecar files are ignored. |
| `KEF_EMBEDDING_MODEL_MISMATCH` | Choose an artifact for the loaded family and, where known, the same model/encoder revision. |
| `KEF_CONDITIONING_MISMATCH` | Use the matching native text encoder and original global conditioning. Anima needs its native tokenizer metadata. |
| `KEF_NEGATIVE_REQUIRED` | Connect a normal negative encoding or return text_cfg to 1. |
| `KEF_NEGATIVE_UNSUPPORTED` | Keep CFG 1 and disconnect negative for this declared distilled profile. |
| `KEF_GUIDANCE_CONFLICT` | Connect MODEL before another node's CFG/sampler wrapper. |
| `KEF_ARTIFACT_INVALID` / `KEF_METHOD_UNSUPPORTED` | Read the specific error, then re-export a supported artifact or use the documented Qwen import. Renaming a file cannot make it compatible. |
| Changing concept_gain does nothing | Select Custom gain_mode. Auto ignores concept_gain. |
| Reducing all blend strengths changes nothing | Style blend normalizes them. Use Custom concept_gain to fade the blend. |

Diagnostics use Python logging under `kef.comfyui`; reports contain metadata and
hashes, not tensor payloads or prompt text. There is no external telemetry.

## Development and licensing

See [validation](docs/validation.md) for unit tests, real ComfyUI CPU integration,
API references and the remaining GPU qualification work. Existing four unified
node IDs and their input order are retained. Older research/CFG-Tri nodes removed
before this version are not restored; migrate those workflows explicitly.

Code is [MIT licensed](LICENSE). Model weights and embeddings retain their own
licenses. No model weights are bundled.
