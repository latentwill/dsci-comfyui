# Validation and release limits

Reviewed against [ComfyUI 0.35.0 source at
7193f56](https://github.com/Comfy-Org/ComfyUI/tree/7193f5627f036701e5efc23beaea20fa37ceaadd).
These checks distinguish API correctness from qualification of generated images.

## Automated coverage

Run the core tests without installing ComfyUI:

```sh
python -m pip install '.[test]'
python -m pytest -q
python -m ruff check __init__.py nodes.py kef_guidance tests
python -m ruff format --check __init__.py nodes.py kef_guidance tests
python -m build
```

The suite covers all 36 model/artifact family pairs, disabled-slot validation,
finite numeric controls and overflow, normalized versus independent strengths,
zero effect, duplicate files, FP32 composition, native artifact readers, safe
legacy loading, content-hash invalidation, conditioning masks and padding,
Anima's adapter boundary, graph links, and isolated custom-node imports.

The core wheel intentionally contains `kef_guidance`, without a top-level
`nodes.py` that could collide with ComfyUI's own module. The source distribution
also includes the custom-node entry point, browser extension, node help and
starter workflows. Install from the repository for ComfyUI use.

## Real ComfyUI CPU integration

Install ComfyUI's dependencies in a test environment and point to its checkout:

```sh
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/integration -q
```

This opt-in suite uses real `ModelPatcher`, `CFGGuider`, `process_conds`, family
`extra_conds`, `calc_cond_batch` and Euler sampling. Small deterministic denoisers
replace the large checkpoint weights. Anima uses its real preprocessing method
with a tiny adapter that records its inputs.

For the original five families it checks that zero effect matches an independent
native baseline exactly, repeated runs work, separate banks retain their own
lengths, and outputs stay finite. On a newer checkout with native Qwen Image
2.1 support the same tests cover its pre-`txt_in` boundary and skip only on
older checkouts. It checks Klein's native 512-token padding, Anima's post-adapter
append and retained padding, and recovery after a denoiser exception. It does
**not** test actual transformer weights or certify generated images.

## Remaining qualification work

Before describing a family/variant as production-qualified, run real checkpoint
and embedding pairs on the intended devices/precisions, recording hashes and
ComfyUI/PyTorch versions. Check:

- Single full endpoint versus the corresponding native KEF path, and zero effect
  versus a deterministic native baseline.
- Fixed-seed single/multiple-concept strength and gain sweeps, with positive and
  negative prompt behavior appropriate to the checkpoint.
- Long prompts, supported prompt batches, low-memory/offload operation,
  quantization, LoRA combinations and cancellation during sampling.
- Anima model/adapter conversion provenance and native endpoint parity.

Qwen Image 2.1's 8,000-step artifact is exercised at the loader and
conditioning boundary using its actual local export. A full checkpoint
and GPU text-to-image comparison against the native Diffusers sampling path
remains necessary; ComfyUI's model detection does not expose a verified
checkpoint/text-encoder revision from a standard loader.

Standard ComfyUI MODEL objects do not usually identify immutable checkpoint,
text encoder or tokenizer revisions, nor same-architecture Base/Turbo variants.
The common endpoint is available without requiring invented loader metadata.
Reports explicitly mark missing provenance/variants as unverified, compare known
identities, and never select a special gain profile from a filename. Automatic
KEF routing does not imply automatic quality optimization or cross-family
embedding conversion.

## Review findings addressed

| Initial issue | Change |
| --- | --- |
| Guidance always raised an unavailable-runtime error | Implemented native GUIDER integration for all five families. |
| Standard MODEL loaders lacked required KEF metadata | Route through native detected architecture configurations; report unknown variants honestly. |
| Anima raw and adapted text share a width | Require native tokenizer metadata and append after normal adapter processing. |
| Klein append could displace native text padding | Preserve 512-token padding before adding concept tokens. |
| Missing native Klein/Anima/Qwen/R2-B readers | Added registered readers and an explicit importer for unlabelled historical Qwen files. |
| NaN/Inf controls and overflow corrupted plans | Validate finite controls and composed coefficients; normalize large relative shares safely. |
| Tiny strengths disappeared under a fixed epsilon | Skip exact-zero coefficients only. |
| Duplicate files required repeated prediction work | Combine coefficients for the same file identity. |
| Metadata/provenance and conditioning checks were incomplete | Check known revisions, unsupported paths, masks, shape, finite values and dtype overflow. |
| Full-file hashing used unbounded memory and raised for missing files | Stream bounded hashes; missing/oversized inputs invalidate cache and receive node diagnostics. |
| Import fallback could mask errors or load ComfyUI's nodes.py | Isolate entry-point imports and remove the colliding module from the wheel. |
| Nodes lacked tooltips, visible diagnostics, help and examples | Added native controls/help, an on-node report and labelled wiring fragments. |

## ComfyUI API references

- [Backend node contracts, validation and cache invalidation](https://docs.comfy.org/custom-nodes/backend/server_overview)
- [Custom data types](https://docs.comfy.org/custom-nodes/backend/more_on_inputs)
- [Custom-node lifecycle and WEB_DIRECTORY](https://docs.comfy.org/custom-nodes/backend/lifecycle)
- [Bundled node help](https://docs.comfy.org/custom-nodes/help_page)
- [Sampler implementation](https://github.com/Comfy-Org/ComfyUI/blob/7193f5627f036701e5efc23beaea20fa37ceaadd/comfy/samplers.py)
- [Native condition processing](https://github.com/Comfy-Org/ComfyUI/blob/7193f5627f036701e5efc23beaea20fa37ceaadd/comfy/model_base.py)
- [Anima preprocessing](https://github.com/Comfy-Org/ComfyUI/blob/7193f5627f036701e5efc23beaea20fa37ceaadd/comfy/ldm/anima/model.py)
- [Klein text position IDs](https://github.com/Comfy-Org/ComfyUI/blob/7193f5627f036701e5efc23beaea20fa37ceaadd/comfy/ldm/flux/model.py)
