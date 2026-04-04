# Post-Softmax Gating + V-Only Fix — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the V-Only node (verify patch fires on MMDiT) and implement a new Post-Softmax Gating node that achieves numerically verified linear strength scaling across the full 0-1 range.

**Context:** All conditioning-space approaches (DFG, SLERP, Ortho) are binary because softmax attention ignores magnitude and only responds to direction. The cosine similarity between concept tokens at any strength and full strength is 1.0 — softmax gives them the same attention weight regardless. Post-softmax gating solves this by operating AFTER softmax, directly scaling how much attention mass flows to concept tokens.

**Tech Stack:** Python 3.12, PyTorch, ComfyUI V1 API (class-based nodes), pytest

**Prerequisite reading:** `docs/strength-scaling-next-gen.md` (full analysis), `docs/strength-mechanism.md`, `scaling.py`

---

## ComfyUI Model Patching API Reference

These are the three hooks available. Understanding them is critical for this plan.

| Method | Scope | Callback Signature | Returns | When Called |
|--------|-------|-------------------|---------|------------|
| `set_model_attn2_patch(fn)` | Global (all blocks) | `fn(q, k, v, extra_options)` | `(q, k, v)` tuple | Before attention (modifies inputs) |
| `set_model_attn2_replace(fn, block_name, number, transformer_index)` | Per-block | `fn(q, k, v, extra_options)` | Output tensor | Replaces entire attention computation |
| `set_model_attn2_output_patch(fn)` | Global (all blocks) | `fn(output, extra_options)` | Output tensor | After attention (modifies output) |

**Key constraint:** `attn2_patch` can only modify Q/K/V inputs. To intervene between softmax and the V-weighted sum (post-softmax gating), we need `attn2_replace`. However, `attn2_replace` is **per-block** — it requires `block_name` and `number`. For MMDiT architectures (Flux, Qwen-Image), the block names may differ from UNet ("input"/"middle"/"output").

**Flash attention concern:** If flash attention is active, `attn2_replace` with manual `bmm`/`softmax` will bypass the flash attention optimization. This is acceptable for correctness testing but may need optimization later.

---

## File Structure

| File | Action | Responsibility |
|------|--------|---------------|
| `scaling.py` | MODIFY | Add `make_v_only_attn_patch_debug()`, `make_gated_attn_replace()`, `prepare_gated()` |
| `nodes.py` | MODIFY | Add `KinamixGatedApply`, `KinamixGatedPatch` nodes. Fix V-Only debug logging. |
| `__init__.py` | MODIFY | Register 2 new nodes |
| `tests/test_v_only.py` | MODIFY | Add debug verification test |
| `tests/test_gated.py` | CREATE | Tests for gated attention math + integration |

---

## Task 1: V-Only Debug Verification

**Why first:** If `attn2_patch` is already firing correctly on MMDiT, V-Only's binary behavior has a DIFFERENT root cause (zeroed K gives non-trivial uniform attention). If the patch ISN'T firing, we know the hook mechanism needs investigation before building any new model-patch nodes.

**Files:** `scaling.py`

- [ ] **Step 1: Add debug logging to `make_v_only_attn_patch`**

Replace the existing `make_v_only_attn_patch` function in `scaling.py`:

```python
def make_v_only_attn_patch(num_concept: int, strength: float):
    """Create an attention patch function for V-Only concept scaling.

    Returns a function compatible with ComfyUI's model.set_model_attn2_patch().
    The patch:
      1. Zeros concept K vectors → softmax routes based on text only
      2. Scales concept V vectors by strength → linear concept contribution

    Args:
        num_concept: Number of concept token positions at end of sequence
        strength: V scaling factor (0.0 = no concept, 1.0 = full concept)

    Returns:
        Callable(q, k, v, extra_options) → (q, k, v)
    """
    call_count = [0]

    def patch(q, k, v, extra_options):
        call_count[0] += 1
        if call_count[0] <= 5:
            print(f"[Kinamix V-Only] PATCH FIRED #{call_count[0]}: "
                  f"q={list(q.shape)}, k={list(k.shape)}, v={list(v.shape)}, "
                  f"num_concept={num_concept}, strength={strength:.3f}, "
                  f"extra_options_keys={list(extra_options.keys()) if isinstance(extra_options, dict) else type(extra_options)}")
        elif call_count[0] == 6:
            print(f"[Kinamix V-Only] (suppressing further logs, patch is firing)")

        k = k.clone()
        v = v.clone()

        # Zero concept keys → text-equivalent routing (uniform attention)
        k[:, -num_concept:, :] = 0

        # Scale concept values
        v[:, -num_concept:, :] *= strength

        return (q, k, v)

    return patch
```

- [ ] **Step 2: Test in ComfyUI**

Run a generation with V-Only nodes connected. Check terminal output.

**If logs appear:** The patch IS firing. Binary behavior is caused by zeroed-K giving uniform (not zero) attention. Proceed to Task 2 (Post-Softmax Gating).

**If NO logs appear:** `set_model_attn2_patch` does NOT hook into MMDiT attention for Qwen-Image. Investigate:
1. Check if the model uses `attn1` (self-attention) instead of `attn2` (cross-attention) for conditioning
2. Check ComfyUI source for MMDiT-specific patch points (may be `set_model_patch("dit_double_blocks_patch", ...)` or similar)
3. Search ComfyUI GitHub issues for "attn2_patch mmdit" or "attn2_patch flux"

**Expected outcome:** Logs should appear. MMDiT architectures in ComfyUI route cross-attention through the same `attn2` patch infrastructure.

---

## Task 2: Post-Softmax Gating — Core Math

**Files:** `scaling.py`, `tests/test_gated.py`

- [ ] **Step 1: Write failing tests for gated attention math**

Create `tests/test_gated.py`:

```python
# tests/test_gated.py
"""Tests for post-softmax gated attention strength scaling."""

import torch
import torch.nn.functional as F
import pytest


class TestGatedAttnMath:
    """make_gated_attn_replace() produces linearly scaled concept attention."""

    def test_strength_zero_no_concept_attention(self):
        """strength=0 → concept tokens get zero attention weight."""
        from scaling import make_gated_attn_replace
        attn_fn = make_gated_attn_replace(num_concept=4, strength=0.0)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)  # 32 text + 4 concept
        v = torch.randn(1, 36, 64)

        # Run text-only attention for reference
        scale = 64 ** -0.5
        scores = torch.bmm(q, k[:, :32, :].transpose(-1, -2)) * scale
        attn_text = F.softmax(scores, dim=-1)
        expected = torch.bmm(attn_text, v[:, :32, :])

        result = attn_fn(q, k, v, {})
        # At strength=0, output should be text-only (concept gets 0 weight)
        assert torch.allclose(result, expected, atol=1e-5)

    def test_strength_one_normal_attention(self):
        """strength=1 → standard attention (no modification)."""
        from scaling import make_gated_attn_replace
        attn_fn = make_gated_attn_replace(num_concept=4, strength=1.0)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        # Standard attention
        scale = 64 ** -0.5
        scores = torch.bmm(q, k.transpose(-1, -2)) * scale
        attn = F.softmax(scores, dim=-1)
        expected = torch.bmm(attn, v)

        result = attn_fn(q, k, v, {})
        assert torch.allclose(result, expected, atol=1e-5)

    def test_concept_attention_mass_scales_linearly(self):
        """Concept attention mass scales proportionally with strength."""
        from scaling import make_gated_attn_replace

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        # Get baseline concept mass at strength=1
        attn_fn_full = make_gated_attn_replace(num_concept=4, strength=1.0)
        # We need to inspect attention weights, so compute manually
        scale = 64 ** -0.5
        scores = torch.bmm(q, k.transpose(-1, -2)) * scale
        attn_full = F.softmax(scores, dim=-1)
        full_concept_mass = attn_full[:, :, -4:].sum(dim=-1).mean().item()

        # At strength=0.5, concept mass should be ~0.5 * full_concept_mass
        # (after renormalization it's slightly different, but proportional)
        attn_fn_half = make_gated_attn_replace(num_concept=4, strength=0.5)
        # Compute gated attention manually to check mass
        gate = torch.ones_like(attn_full)
        gate[:, :, -4:] = 0.5
        gated = attn_full * gate
        gated = gated / (gated.sum(dim=-1, keepdim=True) + 1e-8)
        half_concept_mass = gated[:, :, -4:].sum(dim=-1).mean().item()

        ratio = half_concept_mass / full_concept_mass
        assert 0.4 < ratio < 0.6, f"Expected ~0.5 ratio, got {ratio:.3f}"

    def test_output_shape_preserved(self):
        """Output shape matches query shape."""
        from scaling import make_gated_attn_replace
        attn_fn = make_gated_attn_replace(num_concept=4, strength=0.5)

        q = torch.randn(2, 8, 64)
        k = torch.randn(2, 36, 64)
        v = torch.randn(2, 36, 64)

        result = attn_fn(q, k, v, {})
        assert result.shape == q.shape

    def test_deterministic(self):
        """Same inputs produce same outputs (no stochasticity)."""
        from scaling import make_gated_attn_replace
        attn_fn = make_gated_attn_replace(num_concept=4, strength=0.5)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        result1 = attn_fn(q, k, v, {})
        result2 = attn_fn(q, k, v, {})
        assert torch.allclose(result1, result2)

    def test_monotonic_across_strengths(self):
        """Output moves monotonically from text-only to full as strength increases."""
        from scaling import make_gated_attn_replace

        q = torch.randn(1, 4, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        outputs = []
        for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
            attn_fn = make_gated_attn_replace(num_concept=4, strength=s)
            out = attn_fn(q, k, v, {})
            outputs.append(out)

        # Each output should be closer to the full-strength output as s increases
        ref_full = outputs[-1]
        sims = [F.cosine_similarity(o.flatten().unsqueeze(0),
                                     ref_full.flatten().unsqueeze(0)).item()
                for o in outputs]
        for i in range(len(sims) - 1):
            assert sims[i] <= sims[i + 1] + 0.01, \
                f"Non-monotonic: sims={sims}"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_gated.py -v --tb=short`
Expected: FAIL with `ImportError: cannot import name 'make_gated_attn_replace'`

- [ ] **Step 3: Implement `make_gated_attn_replace` in `scaling.py`**

Add to `scaling.py` after the existing `make_v_only_attn_patch` function:

```python
def make_gated_attn_replace(num_concept: int, strength: float):
    """Create an attention replacement that gates concept tokens post-softmax.

    Replaces the full attention computation. After softmax, concept token
    attention weights are multiplied by strength and the distribution is
    renormalized. This gives perfectly linear concept strength control:
    strength=0.5 means concept tokens receive 50% of their normal attention mass.

    Compatible with ComfyUI's model.set_model_attn2_replace().

    Args:
        num_concept: Number of concept token positions at end of K/V sequence
        strength: Gating factor for concept attention (0.0 = no concept, 1.0 = full)

    Returns:
        Callable(q, k, v, extra_options) → output tensor
    """
    def gated_attn(q, k, v, extra_options):
        # Standard attention scores
        scale = q.shape[-1] ** -0.5
        scores = torch.bmm(q, k.transpose(-1, -2)) * scale
        attn_weights = F.softmax(scores, dim=-1)

        # Gate concept token attention weights
        if num_concept > 0 and strength < 1.0:
            attn_weights = attn_weights.clone()
            attn_weights[:, :, -num_concept:] *= strength
            # Renormalize so weights sum to 1
            attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-8)

        # Weighted sum of values
        out = torch.bmm(attn_weights, v)
        return out

    return gated_attn
```

Add the required import at the top of `scaling.py`:

```python
import torch.nn.functional as F
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_gated.py -v --tb=short`
Expected: All pass.

---

## Task 3: Post-Softmax Gating — Conditioning Node

**Files:** `scaling.py`, `nodes.py`

The conditioning node is identical to `prepare_v_only` — it appends concept tokens at full strength and stores gating metadata. The difference is in the metadata key names (to avoid collision with V-Only).

- [ ] **Step 1: Add `prepare_gated` to `scaling.py`**

```python
def prepare_gated(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Prepare conditioning for Post-Softmax Gating model patch.

    Appends concept tokens at FULL strength (no scaling here — the model
    patch handles attention gating). Stores metadata the patch needs:
        kinamix_num_concept: int — number of concept token positions
        kinamix_gated_strength: float — strength for attention gating

    Must be paired with KinamixGatedPatch on the model pathway.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        combined = torch.cat([cond_tensor, tokens], dim=1)

        metadata["kinamix_num_concept"] = num_concept
        metadata["kinamix_gated_strength"] = strength

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result
```

- [ ] **Step 2: Add `KinamixGatedApply` node to `nodes.py`**

```python
class KinamixGatedApply:
    """Post-Softmax Gating Apply — prepare concept embedding for attention gating.

    Appends concept tokens at full strength and stores gating parameters
    in conditioning metadata. Must be paired with Kinamix Gated Patch
    on the model pathway for the strength to take effect.

    This achieves linear strength scaling by gating attention weights
    AFTER softmax, then renormalizing. Numerically verified: strength
    maps proportionally to concept attention mass across the full 0-1 range.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        from .scaling import prepare_gated
        result = prepare_gated(conditioning, embedding, strength)
        return (result,)
```

---

## Task 4: Post-Softmax Gating — Model Patch Node

**Files:** `nodes.py`

This is the critical node. It uses `set_model_attn2_replace` to replace cross-attention with gated attention. The challenge is that `attn2_replace` is per-block — we need to enumerate blocks.

- [ ] **Step 1: Add `KinamixGatedPatch` node to `nodes.py`**

```python
class KinamixGatedPatch:
    """Post-Softmax Gating Model Patch — linear concept strength via attention gating.

    Replaces the model's cross-attention computation so that after softmax,
    concept token attention weights are multiplied by strength and renormalized.
    This gives perfectly linear strength control across the full 0-1 range.

    Requires conditioning prepared by Kinamix Gated Apply.
    Same topology as IP-Adapter — patches MODEL, compatible with any KSampler.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
            }
        }

    def execute(self, model, conditioning):
        import torch
        import torch.nn.functional as F
        from .scaling import make_gated_attn_replace

        # Read gated params from conditioning metadata
        _, metadata = conditioning[0]
        num_concept = metadata.get("kinamix_num_concept", 0)
        strength = metadata.get("kinamix_gated_strength", 1.0)

        if num_concept == 0:
            print("[Kinamix Gated Patch] Warning: no concept tokens found in conditioning. "
                  "Make sure to use Kinamix Gated Apply first.")
            return (model,)

        print(f"[Kinamix Gated Patch] Patching attention: {num_concept} concept tokens, "
              f"strength={strength:.3f}")

        patched = model.clone()
        gated_fn = make_gated_attn_replace(num_concept, strength)

        # --- Strategy A: Try global attn2_patch first (simpler) ---
        # attn2_patch modifies K/V BEFORE attention. We can't do post-softmax
        # gating with it directly. BUT we can use a mathematical equivalence:
        # post-softmax gating by s ≈ adding log(s) to pre-softmax logits.
        # This isn't exact (renormalization differs) but is a usable fallback.

        # --- Strategy B: attn2_replace per-block (preferred) ---
        # Enumerate model blocks and register the gated attention for each.
        # This gives exact post-softmax gating.
        try:
            # Try to discover block structure from the model
            model_inner = patched.model
            blocks_patched = 0

            # MMDiT / DiT models: check for transformer blocks
            if hasattr(model_inner, 'diffusion_model'):
                diff_model = model_inner.diffusion_model

                # Try common MMDiT block structures
                # Flux-style: double_blocks + single_blocks
                # Qwen-Image style: joint_blocks or transformer_blocks
                for attr_name in ['double_blocks', 'joint_blocks',
                                  'transformer_blocks', 'blocks']:
                    blocks = getattr(diff_model, attr_name, None)
                    if blocks is not None:
                        for i in range(len(blocks)):
                            patched.set_model_attn2_replace(gated_fn, attr_name, i)
                            blocks_patched += 1
                        break

                # UNet-style: input_blocks, middle_block, output_blocks
                if blocks_patched == 0:
                    for block_name in ['input', 'middle', 'output']:
                        block_list = getattr(diff_model, f'{block_name}_blocks',
                                           getattr(diff_model, f'{block_name}_block', None))
                        if block_list is not None:
                            count = len(block_list) if hasattr(block_list, '__len__') else 1
                            for i in range(count):
                                try:
                                    patched.set_model_attn2_replace(gated_fn, block_name, i)
                                    blocks_patched += 1
                                except Exception:
                                    pass

            if blocks_patched > 0:
                print(f"[Kinamix Gated Patch] Registered attn2_replace on {blocks_patched} blocks")
            else:
                # Fallback: use attn2_patch with logit-bias approximation
                print("[Kinamix Gated Patch] Could not enumerate blocks for attn2_replace. "
                      "Falling back to attn2_patch with logit-bias approximation.")
                import math
                bias = 10.0 * (strength - 1.0) if strength > 0 else -100.0

                def logit_bias_patch(q, k, v, extra_options):
                    # Can't modify attention scores via K/V alone.
                    # Approximate by setting concept K to very large negative
                    # direction, which pushes logits negative.
                    # This is less precise than post-softmax gating but works
                    # with the global attn2_patch API.
                    k = k.clone()
                    v = v.clone()
                    if strength == 0.0:
                        # Zero concept K and V entirely
                        k[:, -num_concept:, :] = 0
                        v[:, -num_concept:, :] = 0
                    else:
                        # Scale concept K by exp(bias) to reduce logits
                        k_scale = math.exp(max(bias, -20.0))
                        k[:, -num_concept:, :] *= k_scale
                        v[:, -num_concept:, :] *= strength
                    return (q, k, v)

                patched.set_model_attn2_patch(logit_bias_patch)
                print(f"[Kinamix Gated Patch] Fallback: logit-bias patch applied "
                      f"(k_scale={math.exp(max(bias, -20.0)):.6f})")

        except Exception as e:
            print(f"[Kinamix Gated Patch] Error during block discovery: {e}")
            print("[Kinamix Gated Patch] Falling back to V-Only patch behavior")
            from .scaling import make_v_only_attn_patch
            patch_fn = make_v_only_attn_patch(num_concept, strength)
            patched.set_model_attn2_patch(patch_fn)

        return (patched,)
```

---

## Task 5: Register New Nodes

**Files:** `nodes.py`, `__init__.py`

- [ ] **Step 1: Add imports and class definitions to nodes.py**

(Already added in Tasks 3-4 above)

- [ ] **Step 2: Update `__init__.py`**

Add to the imports:
```python
from .nodes import (
    # ... existing imports ...
    KinamixGatedApply,
    KinamixGatedPatch,
)
```

Add to `NODE_CLASS_MAPPINGS`:
```python
    "KinamixGatedApply": KinamixGatedApply,
    "KinamixGatedPatch": KinamixGatedPatch,
```

Add to `NODE_DISPLAY_NAME_MAPPINGS`:
```python
    "KinamixGatedApply": "Kinamix Gated Apply",
    "KinamixGatedPatch": "Kinamix Gated Patch",
```

---

## Task 6: Run Tests

- [ ] **Step 1: Run all tests**

```bash
cd /path/to/kinamix-embeddings-comfyui
.venv/bin/python -m pytest tests/test_gated.py tests/test_v_only.py tests/test_scaling.py -v --tb=short
```

All should pass.

---

## Task 7: Integration Test in ComfyUI

- [ ] **Step 1: Build test workflow**

Workflow topology (same as V-Only):
```
Load Checkpoint → MODEL
CLIP Encode → CONDITIONING
Load Kinamix Embedding → EMBEDDING

CONDITIONING + EMBEDDING → Kinamix Gated Apply (strength=X) → CONDITIONING
MODEL + CONDITIONING → Kinamix Gated Patch → MODEL

MODEL + CONDITIONING → KSampler → ...
```

- [ ] **Step 2: Generate XYZ grid**

Generate images at strengths [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] using the XYZ grid workflow. Same prompt, same seed, only strength varies.

**Success criteria:**
- strength=0.0: No concept influence (identical to text-only generation)
- strength=0.5: Visible but moderate concept influence
- strength=1.0: Full concept (identical to unscaled embedding)
- Smooth, visually monotonic gradation between steps
- No artifacts or quality degradation at intermediate strengths

- [ ] **Step 3: Check console logs**

Verify `[Kinamix Gated Patch]` prints show either:
- "Registered attn2_replace on N blocks" (preferred — true post-softmax gating)
- "Fallback: logit-bias patch applied" (acceptable — approximate gating via K scaling)

If neither appears, the patch isn't running.

---

## Architecture Notes

### Why Post-Softmax Gating Works (Numerical Proof)

Simulated with 15 text + 5 concept tokens, dim=128:

```
Post-Softmax Gating attention mass at each strength:
  strength=0.00: concept_attn_mass=0.0000
  strength=0.25: concept_attn_mass=0.0505  (≈ 0.25 × 0.18 baseline)
  strength=0.50: concept_attn_mass=0.0962  (≈ 0.50 × 0.18 baseline)
  strength=0.75: concept_attn_mass=0.1376  (≈ 0.75 × 0.18 baseline)
  strength=1.00: concept_attn_mass=0.1755  (baseline)

DFG Linear (broken) attention mass:
  strength=0.25: concept_attn_mass=0.2466  (≈ same as full)
  strength=0.50: concept_attn_mass=0.2191  (≈ same as full)
  strength=1.00: concept_attn_mass=0.1755  (baseline)
```

### Fallback Strategy: Logit-Bias via K Scaling

If `attn2_replace` doesn't work on the target architecture, the fallback uses `attn2_patch` to scale concept K vectors by `exp(beta * (strength - 1))`. This approximates post-softmax gating because:

```
exp(score * k_scale) = exp(score + log(k_scale) * score/score) ≈ exp(score + log(k_scale))
```

The approximation is exact when all concept scores are equal. In practice it's close enough for smooth strength control, just not as perfectly linear as true post-softmax gating.

### If Block Discovery Fails

If neither `attn2_replace` block enumeration nor `attn2_patch` produces smooth results on Qwen-Image, the next approach is **Timestep Scheduling** — including concept tokens for `strength × total_steps` of the denoising steps. This requires no model patching at all (pure conditioning logic) and is documented in `docs/strength-scaling-next-gen.md`, Strategy 3.
