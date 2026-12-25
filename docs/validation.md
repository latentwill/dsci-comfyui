# Validation

## Test Suites

Run the ComfyUI-independent suite:

```sh
python -m pip install '.[test]'
python -m ruff check __init__.py nodes.py dsci_guidance kef_guidance tests
python -m ruff format --check __init__.py nodes.py dsci_guidance kef_guidance tests
python -m pytest -q
python -m build
```

Run the real ComfyUI CPU integration suite across all six model families
(`qwen-image`, `qwen-image-2.1`, `krea2`, `flux2-klein-9b`, `z-image`, `anima`):

```sh
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/integration -q
```

Verified against ComfyUI 0.38.0 (`43444cbf3c73a160276ea5044d073b3c3b8cec6b`)
and all 42 paper `.safetensors` banks covering every model family.

## What Is Covered

- All 36 model/artifact cross-family matrix checks (including disabled slots).
- Both `dsci-*` and legacy `kef-*` artifact formats, auxiliary trainer tensor
  filtering (`dsci_training.*` / `kef_training.*`), and safe `weights_only=True`
  `.pt` loading.
- `DSCI*` primary nodes and deprecated `KEF*` workflow compatibility aliases.
- `Auto` gain (`g = c`), `Custom` gain, `Independent` and `Style blend` modes,
  duplicate-branch deduplication, structural zero removal, and FP32/FP64 delta
  composition.
- Universal `token_strength` anchor interpolation across all six families
  (including Anima post-adapter append).
- Warning-only same-family cross-checkpoint transfer (e.g., Krea 2 RAW → Turbo,
  Z Image Base → Turbo).
- Original Qwen Image packed-token (`2×2 × 16`) velocity norm rescaling and
  automatic `0.02`-terminal dynamic-shifted schedules for both Qwen Image and
  Qwen Image 2.1.
- Real ComfyUI `ModelPatcher`, `CFGGuider`, `process_conds`, `extra_conds`,
  `calc_cond_batch`, and Euler sampling lifecycle, including exception cleanup.
