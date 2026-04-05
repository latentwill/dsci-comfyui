# MMDiT Modulation Model — Research Thread

**Status:** Future project — not currently blocking. Conditioning-space methods are shipping.

## Problem

ComfyUI's model patching API (`set_model_attn1_patch`, `set_model_attn1_output_patch`, `set_model_attn2_*`) promises hook points into the attention computation. On Qwen-Image MMDiT, none of them fire reliably:

| Method | Status |
|--------|--------|
| `set_model_attn2_patch` | no-op (Exp 4, 5) |
| `set_model_attn2_replace` | no-op (Exp 5) |
| `set_model_attn1_patch` | fires, but K/V manipulation is binary (Exp 11, 12, 14) |
| `set_model_attn1_output_patch` | no-op (Exp 22) |

**Root cause:** The MMDiT attention blocks run as fused operations (likely `F.scaled_dot_product_attention`). ComfyUI's patch hooks expect an unfused attention implementation where Q/K/V and output are accessible separately. The fused implementation bypasses these hooks.

## Proposed Solution

Fork `QwenImageTransformer2DModel` to create a custom model class with explicit modulation points:

```python
class ModulableMMDiTAttention(nn.Module):
    def forward(self, x):
        q, k, v = self.to_qkv(x)
        
        # Hook 1: pre-attention (K/V modulation)
        q, k, v = self.pre_attn_hook(q, k, v)
        
        attn_weights = softmax(q @ k.T / sqrt(d))
        
        # Hook 2: post-softmax (attention weight modulation)
        attn_weights = self.post_softmax_hook(attn_weights)
        
        output = attn_weights @ v
        
        # Hook 3: post-attention (output residual injection)
        output = self.post_attn_hook(output)
        
        return output
```

Each hook defaults to identity. External code registers callbacks. Same weights, same config — just unfused attention with modulation points.

## What This Unlocks

- **Post-softmax gating (Exp 5):** Proven math (near-perfect linear response in simulation), failed only because the hook didn't fire. Would provide genuinely linear concept strength control.
- **Activation steering (Exp 22):** Proximity-based concept residual injection at every transformer block. Operates on ALL tokens (image + text), independent of prompt length.
- **Per-block control:** Different concept strength at different depths. Early blocks = composition, late blocks = detail.
- **Attention weight visualization:** See exactly where concept tokens are attended to, enabling diagnostic tools.

## Requirements

- Custom model loader for ComfyUI
- Weight compatibility (same state_dict, different class)
- Performance consideration: unfusing attention loses flash attention optimization. Could selectively unfuse only when patches are registered.
- Need to understand QwenImageTransformer2DModel's exact attention implementation (which class, which forward method).

## Estimated Scope

Medium project. Main work is:
1. Identify the exact attention class in the Qwen-Image model
2. Subclass it with hook points
3. Build a ComfyUI model loader that swaps in the modulated version
4. Re-test Exp 5 and Exp 22 on the modulated model
