# Artifact Contracts

DSCI artifacts are `.safetensors` files (or safe `weights_only=True` `.pt`
dictionaries) with dense, finite floating-point tensors. Maximum file size is
512 MiB.

## Common Format (`dsci-guidance-v1` / `kef-guidance-v1`)

| Field | Requirement |
| --- | --- |
| `format` | `dsci-guidance-v1` or `kef-guidance-v1` (also accepted when omitted with common fields) |
| `schema_version` | `1` |
| `family` | `qwen-image`, `qwen-image-2.1`, `krea2`, `flux2-klein-9b`, `z-image`, or `anima` |
| `method`, `method_version` | `append`, `1` |
| `num_tokens` | Positive count matching axis 0 |
| `injection_space` | Family doorway from the table below |
| `anchor_semantics` | `none` (`tokens`), `reference` (`tokens`, `anchor`), or `anchor-plus-residual` (`anchor`, `residual`) |

| Family | Tensor shape | `injection_space` |
| --- | --- | --- |
| `qwen-image` | `(N, 3584)` | `pre-text-normalization` |
| `qwen-image-2.1` | `(N, 4096)` | `post_encoder_pre_txt_in` |
| `krea2` | `(N, 12, 2560)` | `pre-text-fusion` (also `num_text_layers=12`) |
| `flux2-klein-9b` | `(N, 12288)` | `pre-text-projection` |
| `z-image` | `(N, 2560)` | `post-qwen3-penultimate-pre-cap-embedder` |
| `anima` | `(N, 1024)` | `post-text-adapter` |

Auxiliary trainer tensors prefixed with `dsci_training.` or `kef_training.` are
ignored on load so every artifact exported by `dsci-training` loads directly.

## Supported Native & Legacy Readers

- **Qwen Image:** `dsci-qwen-image-append-v1`, `kef-qwen-image-append-v1`
  (`tokens` or `concept_tokens`), legacy `method=dsci`, and unlabeled
  `.safetensors`/`.pt` `(N, 3584)` banks (resolved by connected `MODEL`).
- **Qwen Image 2.1:** `dsci.qwen-image-2.1.v1` and `kef.qwen-image-2.1.dsci.v1`
  (`tokens`, `anchor`; FP16/BF16/FP32 accepted and cast to FP32).
- **Krea 2:** `dsci-krea2-layerwise-v1` and `kef-krea2-layerwise-v1`
  (`tokens`, `anchor` shaped `(N, 12, 2560)`).
- **FLUX.2 Klein 9B:** `dsci-flux2-v1` and `kef-flux2-dsci-v1`
  (`anchor`, `residual` shaped `(N, 12288)`, layers 9/18/27).
- **Z Image:** `dsci-z-image-v2`, `kef-z-image-dsci-v2` (`anchor`, `residual`),
  and `kef-zimage-research-v1` (`anchor`, `delta` shaped `(1, N, 2560)` or
  `(N, 2560)` with `mode=append`, `carrier_mode=separate`).
- **Anima:** `dsci-anima-post-adapter-v1` and `kef-anima-post-adapter-v1`
  (`tokens`, `anchor`, `route=append`).

Same-family differences in `model_id`, `variant`, or revision metadata produce
informational warnings in `diagnostic_report` rather than blocking loading.
Cross-family mismatches and nonfinite/malformed tensors always fail cleanly.
