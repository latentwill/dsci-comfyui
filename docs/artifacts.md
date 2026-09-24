# Artifact contracts

The common `kef-guidance-v1` safetensors format has string metadata and dense,
finite floating-point tensors. It records:

| Field | Requirement |
| --- | --- |
| `format` | `kef-guidance-v1` (also accepted without a format tag when all common fields are present) |
| `schema_version` | `1` |
| `family` | `qwen-image`, `qwen-image-2.1`, `krea2`, `flux2-klein-9b`, `z-image`, or `anima` |
| `method`, `method_version` | `append`, `1` |
| `num_tokens` | Positive count matching the first tensor axis |
| `injection_space` | Exact family boundary in the table below |
| `anchor_semantics` | `none`, `reference`, or `anchor-plus-residual` |

| Family | Tensor shape | `injection_space` |
| --- | --- | --- |
| qwen-image | `(N, 3584)` | `pre-text-normalization` |
| qwen-image-2.1 | `(N, 4096)` | `post_encoder_pre_txt_in` |
| krea2 | `(N, 12, 2560)` | `pre-text-fusion` |
| flux2-klein-9b | `(N, 12288)` | `pre-text-projection` |
| z-image | `(N, 2560)` | `post-qwen3-penultimate-pre-cap-embedder` |
| anima | `(N, 1024)` | `post-text-adapter` |

Krea additionally requires `num_text_layers=12`. Optional `hidden_dim`,
`text_hidden_dim`, and `stacked_dim` must agree with the native per-token width
(Krea uses 2560 here, not the packed 30720 conditioning width).

With `anchor_semantics=none`, store only `tokens`. With `reference`, store
`tokens` and `anchor`; the full endpoint is `tokens`. With
`anchor-plus-residual`, store `anchor` and `residual`; the full endpoint is their
FP32 sum. All stored banks must have the same shape. Do not include a competing
`tokens` endpoint with anchor-plus-residual semantics.

Record `model_id`, `model_revision`, `text_encoder_revision`, `tokenizer_revision`,
`adapter_revision`, `model_identity` and `variant` when available. Revision fields,
if present, must be immutable 40-character commit hashes. Known loader/artifact
mismatches are rejected; absent loader provenance is reported as unverified.
The format does not certify identity or perceptual compatibility by itself.

## Native readers

- **Qwen Image 2.1:** `kef.qwen-image-2.1.dsci.v1` requires FP32 `tokens`
  and `anchor`, each `(N,4096)` for 1–256 tokens, plus its JSON `identity`
  and `provenance`. The native identity pins Qwen/Qwen-Image-2.1 model
  revision `b3179ad355be050328e483a9dfdd9e60cd62adfa` and audited
  Diffusers revision `80c7ed262aeffbeb43ef13ae04baeb9b84515a69`,
  boundary `post_encoder_pre_txt_in`, and route
  `append_text_before_target_slots`. The normalized family is distinct from
  Qwen Image 1; its endpoint is the stored `tokens`, not `anchor + tokens`.
  The model revision is compared with the loader only if the loader reports
  it. Standard ComfyUI loaders do not prove the exact checkpoint or encoder
  revision, so match them manually.
- **Krea:** `kef-krea2-layerwise-v1` preserves tokens and anchor, requiring the
  explicitly recorded layer layout and token count.
- **Z Image v2:** `kef-z-image-dsci-v2` requires backend `z-image`, model ID and
  immutable revision; the endpoint is anchor plus residual in FP32.
- **Z Image research:** `kef-zimage-research-v1` requires JSON route metadata with
  `mode=append`, `carrier_mode=separate`, `direction_only=false` (or absent), and
  a matching token count. Singleton bank axes are removed and native `delta` is
  retained as `residual`. The endpoint follows the trainer's exact full-strength
  expression `anchor + ((anchor + delta) - anchor)` in FP32. Inline and other
  research routes are rejected.
- **Klein:** `kef-flux2-dsci-v1` requires backend `klein-base-9b` or `klein-9b`,
  `stacked_dim=12288` and native space `qwen3-8b-stacked-layers-9-18-27`.
  The normalized boundary is `pre-text-projection`; the native space is retained
  as `native_injection_space`. Anchor and residual values are preserved.
- **Anima:** `kef-anima-post-adapter-v1` requires `route=append`, tokens, anchor and
  JSON provenance with a nonempty `model_identity`. The token count is read from
  this registered format's tensor. Model identity is retained for comparison.
- **Legacy Qwen:** method `dsci`, appended token position and explicit
  `family=qwen-image` or `encoder=qwen2.5-vl`. The native method is retained as
  `native_method`; the normalized method is `append`. Missing family provenance
  needs the explicit one-time importer described in the README.

Legacy `.pt` files must be tensor/metadata dictionaries loadable with
`torch.load(weights_only=True)`. They use the same contracts. File content is
hashed from one immutable byte snapshot. A content-bound migration record can
add missing metadata but cannot overwrite an existing assertion. Unknown
formats, tensor keys, methods, nonfinite tensors and oversized files fail before
sampling. No family is guessed from a filename or tensor width alone.
