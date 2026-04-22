# Attention-Level Strength Strategies — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add three new strength strategies (Dual KV Scaling, Output DFG, Corridor-Gated KV) that operate at or after the attention computation, bypassing softmax's direction-only sensitivity.

**Architecture:** Each strategy gets its own function(s) in `scaling.py`, node class(es) in `nodes.py`, registration in `__init__.py`, and test file. All three reuse existing patterns: Apply+Patch node pairs for model patches, single conditioning node for Output DFG. The strategies are independent — each can ship and be tested alone.

**Tech Stack:** Python 3.11, PyTorch, ComfyUI V1 node API, pytest

---

## File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `scaling.py` | MODIFY | Add `make_dual_kv_attn1_patch`, `apply_output_dfg`, `prepare_corridor_kv`, `make_corridor_kv_attn1_patch` |
| `nodes.py` | MODIFY | Add `KinamixDualKVApply`, `KinamixDualKVPatch`, `KinamixOutputDFG`, `KinamixCorridorKVApply`, `KinamixCorridorKVPatch` |
| `__init__.py` | MODIFY | Register 5 new nodes |
| `tests/test_dual_kv.py` | CREATE | Tests for Dual KV Scaling strategy |
| `tests/test_output_dfg.py` | CREATE | Tests for Output DFG strategy |
| `tests/test_corridor_kv.py` | CREATE | Tests for Corridor-Gated KV strategy |

---

## Task 1: Dual KV Scaling — Tests & Implementation

**Why first:** Simplest change — 3 lines different from existing K-only `make_gated_attn1_patch`. Highest confidence of working. If this shows any gradient, the KV mechanism is validated for Corridor KV too.

**Files:**
- Modify: `scaling.py` (add `make_dual_kv_attn1_patch` after `make_gated_attn1_patch` at line ~236)
- Modify: `nodes.py` (add `KinamixDualKVApply` and `KinamixDualKVPatch`)
- Modify: `__init__.py` (register 2 new nodes)
- Create: `tests/test_dual_kv.py`

### Conditioning prep

Dual KV reuses `prepare_gated_attn1` exactly — same conditioning prep, same metadata keys. The only difference is the patch function. We add a new metadata key `kinamix_dual_kv_strength` so Apply/Patch pairs don't cross-wire.

- [ ] **Step 1: Write failing tests for `make_dual_kv_attn1_patch`**

Create `tests/test_dual_kv.py`:

```python
# tests/test_dual_kv.py
"""Tests for Dual KV Scaling — K+V gating on attn1."""

import torch
import pytest


class TestDualKVPrep:
    """Conditioning prep reuses gated_attn1 pattern with dual_kv metadata key."""

    def test_concept_tokens_appended(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import prepare_dual_kv
        result = prepare_dual_kv(conditioning, embedding, strength=0.3)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_metadata_stored(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_dual_kv
        result = prepare_dual_kv(conditioning, embedding, strength=0.7)
        _, metadata = result[0]
        assert metadata["kinamix_num_concept"] == 4
        assert metadata["kinamix_dual_kv_strength"] == pytest.approx(0.7)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import prepare_dual_kv
        result = prepare_dual_kv(conditioning, embedding, strength=0.5)
        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import prepare_dual_kv
        with pytest.raises(ValueError, match="doesn't match"):
            prepare_dual_kv(conditioning, embedding, strength=0.5)


class TestDualKVPatch:

    def test_text_keys_unchanged_3d(self):
        from scaling import make_dual_kv_attn1_patch
        patch_fn = make_dual_kv_attn1_patch(num_concept=4, strength=0.5)
        q = torch.randn(1, 40, 64)
        k = torch.randn(1, 40, 64)
        v = torch.randn(1, 40, 64)
        original_k_text = k[:, :-4, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, :-4, :], original_k_text)

    def test_text_values_unchanged_3d(self):
        from scaling import make_dual_kv_attn1_patch
        patch_fn = make_dual_kv_attn1_patch(num_concept=4, strength=0.5)
        q = torch.randn(1, 40, 64)
        k = torch.randn(1, 40, 64)
        v = torch.randn(1, 40, 64)
        original_v_text = v[:, :-4, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(v_out[:, :-4, :], original_v_text)

    def test_concept_keys_scaled_3d(self):
        from scaling import make_dual_kv_attn1_patch
        patch_fn = make_dual_kv_attn1_patch(num_concept=4, strength=0.3)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_k_concept = k[:, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, -4:, :], original_k_concept * 0.3)

    def test_concept_values_scaled_3d(self):
        from scaling import make_dual_kv_attn1_patch
        patch_fn = make_dual_kv_attn1_patch(num_concept=4, strength=0.3)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_v_concept = v[:, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(v_out[:, -4:, :], original_v_concept * 0.3)

    def test_strength_zero_zeros_both_kv(self):
        from scaling import make_dual_kv_attn1_patch
        patch_fn = make_dual_kv_attn1_patch(num_concept=4, strength=0.0)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, -4:, :], torch.zeros(1, 4, 64))
        assert torch.allclose(v_out[:, -4:, :], torch.zeros(1, 4, 64))

    def test_strength_one_preserves_both_kv(self):
        from scaling import make_dual_kv_attn1_patch
        patch_fn = make_dual_kv_attn1_patch(num_concept=4, strength=1.0)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_k = k[:, -4:, :].clone()
        original_v = v[:, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, -4:, :], original_k)
        assert torch.allclose(v_out[:, -4:, :], original_v)

    def test_4d_tensor_handling(self):
        from scaling import make_dual_kv_attn1_patch
        patch_fn = make_dual_kv_attn1_patch(num_concept=4, strength=0.5)
        q = torch.randn(1, 28, 40, 64)
        k = torch.randn(1, 28, 40, 64)
        v = torch.randn(1, 28, 40, 64)
        original_k_concept = k[:, :, -4:, :].clone()
        original_v_concept = v[:, :, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, :, -4:, :], original_k_concept * 0.5)
        assert torch.allclose(v_out[:, :, -4:, :], original_v_concept * 0.5)
        # Text positions unchanged
        assert torch.allclose(k_out[:, :, :-4, :], k[:, :, :-4, :])
        assert torch.allclose(v_out[:, :, :-4, :], v[:, :, :-4, :])

    def test_query_unchanged(self):
        from scaling import make_dual_kv_attn1_patch
        patch_fn = make_dual_kv_attn1_patch(num_concept=4, strength=0.5)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_q = q.clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(q_out, original_q)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_dual_kv.py -v`
Expected: All FAIL with `ImportError: cannot import name 'prepare_dual_kv'` / `'make_dual_kv_attn1_patch'`

- [ ] **Step 3: Implement `prepare_dual_kv` and `make_dual_kv_attn1_patch` in `scaling.py`**

Add after the existing `make_gated_attn1_patch` function (after line 236):

```python
def prepare_dual_kv(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Prepare conditioning for Dual KV model patch.

    Appends concept tokens at FULL strength. Stores metadata the
    attn1 patch needs to scale both K and V for concept positions.
    Must be paired with KinamixDualKVPatch on the model pathway.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        combined = torch.cat([cond_tensor, tokens], dim=1)

        metadata["kinamix_num_concept"] = num_concept
        metadata["kinamix_dual_kv_strength"] = strength

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result


def make_dual_kv_attn1_patch(num_concept: int, strength: float):
    """Create an attn1 patch that scales BOTH K and V for concept tokens.

    Double suppression: at strength s, concept contribution is approximately
    s * f(s) where f(s) is the softmax response. At s=0, both K=0 and V=0
    guarantee exactly zero concept contribution (unlike K-only which leaves
    ~13% residual via uniform attention on full-strength V vectors).

    Handles both 3D [B, seq, D] and 4D [B, heads, seq, D] tensors.
    """
    def patch(q, k, v, extra_options):
        k = k.clone()
        v = v.clone()

        if k.ndim == 4:
            k[:, :, -num_concept:, :] *= strength
            v[:, :, -num_concept:, :] *= strength
        else:
            k[:, -num_concept:, :] *= strength
            v[:, -num_concept:, :] *= strength

        return (q, k, v)

    return patch
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_dual_kv.py -v`
Expected: All 13 tests PASS

- [ ] **Step 5: Add node classes in `nodes.py`**

Add after `KinamixGatedAttn1Patch` class (after line 460):

```python
class KinamixDualKVApply:
    """Dual KV Apply — prepare concept embedding for K+V scaling.

    Scales BOTH K and V vectors for concept tokens, creating double
    suppression: at s=0 concept contribution is exactly zero.
    Must be paired with Kinamix Dual KV Patch on the model pathway.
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
                    "default": 0.5, "min": 0.0, "max": 1.0,
                    "step": 0.05, "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        from .scaling import prepare_dual_kv
        result = prepare_dual_kv(conditioning, embedding, strength)
        return (result,)


class KinamixDualKVPatch:
    """Dual KV Model Patch — double suppression concept strength via K+V scaling.

    Patches attn1 to scale BOTH K and V vectors for concept tokens.
    At s=0: K=0 + V=0 = zero concept contribution (guaranteed).
    At s=1: natural attention + full values = complete concept.
    Requires conditioning prepared by Kinamix Dual KV Apply.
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
        from .scaling import make_dual_kv_attn1_patch

        _, metadata = conditioning[0]
        num_concept = metadata.get("kinamix_num_concept", 0)
        strength = metadata.get("kinamix_dual_kv_strength", 1.0)

        if num_concept == 0:
            print("[Kinamix Dual KV] Warning: no concept tokens found. "
                  "Use Kinamix Dual KV Apply first.")
            return (model,)

        print(f"[Kinamix Dual KV] Patching attn1: {num_concept} concept tokens, "
              f"strength={strength:.3f}")

        patched = model.clone()
        patch_fn = make_dual_kv_attn1_patch(num_concept, strength)
        patched.set_model_attn1_patch(patch_fn)

        return (patched,)
```

- [ ] **Step 6: Register nodes in `__init__.py`**

Add to imports:
```python
from .nodes import (
    # ... existing imports ...
    KinamixDualKVApply,
    KinamixDualKVPatch,
)
```

Add to `NODE_CLASS_MAPPINGS`:
```python
    "KinamixDualKVApply": KinamixDualKVApply,
    "KinamixDualKVPatch": KinamixDualKVPatch,
```

Add to `NODE_DISPLAY_NAME_MAPPINGS`:
```python
    "KinamixDualKVApply": "Kinamix Dual KV Apply",
    "KinamixDualKVPatch": "Kinamix Dual KV Patch",
```

- [ ] **Step 7: Run all tests to verify nothing broke**

Run: `python3 -m pytest tests/test_dual_kv.py tests/test_gated_attn1.py tests/test_noise_corrupt.py tests/test_v_only.py tests/test_apply.py -v`
Expected: All pass (except the pre-existing `test_cosine_similarity_increases_with_strength` noise floor issue)

- [ ] **Step 8: Commit**

```bash
git add scaling.py nodes.py __init__.py tests/test_dual_kv.py
git commit -m "feat: Dual KV Scaling — K+V attn1 patch for double suppression strength"
```

---

## Task 2: Output DFG via Multi-Conditioning — Tests & Implementation

**Why second:** Guaranteed linear by construction (no softmax in our scaling path). Pure conditioning manipulation — no model patching needed. Tests whether ComfyUI's native `calc_cond_batch` blends correctly with different-length conditioning entries.

**Files:**
- Modify: `scaling.py` (add `apply_output_dfg`)
- Modify: `nodes.py` (add `KinamixOutputDFG`)
- Modify: `__init__.py` (register 1 new node)
- Create: `tests/test_output_dfg.py`

### Design

This strategy creates TWO conditioning entries:
- Entry A: text+concept tokens, weighted by `strength` via metadata `"strength"` key
- Entry B: text-only tokens, weighted by `1 - strength`

ComfyUI's `calc_cond_batch` processes each entry separately (different seq lengths = separate model passes) and blends outputs: `s * ε_A + (1-s) * ε_B`. Standard CFG applies after. Result: concept contribution is `cfg * s * (ε_A - ε_B)` — perfectly linear in s.

No model patch. Single conditioning node. 50% compute increase (3 model passes per step vs 2).

- [ ] **Step 1: Write failing tests for `apply_output_dfg`**

Create `tests/test_output_dfg.py`:

```python
# tests/test_output_dfg.py
"""Tests for Output DFG — multi-conditioning concept blending."""

import torch
import pytest


class TestOutputDFG:

    def test_returns_two_conditioning_entries(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        assert len(result) == 2, f"Expected 2 entries, got {len(result)}"

    def test_entry_a_has_concept_tokens(self, make_conditioning, make_embedding_dict):
        """Entry A (text+concept) should have extended seq_len."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        cond_a, meta_a = result[0]
        assert cond_a.shape[1] == 36, f"Entry A should have 32+4=36 tokens, got {cond_a.shape[1]}"

    def test_entry_b_is_text_only(self, make_conditioning, make_embedding_dict):
        """Entry B (text-only) should have original seq_len."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        cond_b, meta_b = result[1]
        assert cond_b.shape[1] == 32, f"Entry B should have 32 tokens, got {cond_b.shape[1]}"

    def test_entry_a_strength_metadata(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.7)
        _, meta_a = result[0]
        assert meta_a["strength"] == pytest.approx(0.7)

    def test_entry_b_strength_metadata(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.7)
        _, meta_b = result[1]
        assert meta_b["strength"] == pytest.approx(0.3)

    def test_strengths_sum_to_one(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
            result = apply_output_dfg(conditioning, embedding, strength=s)
            _, meta_a = result[0]
            _, meta_b = result[1]
            total = meta_a["strength"] + meta_b["strength"]
            assert total == pytest.approx(1.0), f"Strengths don't sum to 1.0 at s={s}: {total}"

    def test_strength_zero_entry_a_weight_zero(self, make_conditioning, make_embedding_dict):
        """At s=0, concept entry has zero weight → pure text."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.0)
        _, meta_a = result[0]
        _, meta_b = result[1]
        assert meta_a["strength"] == pytest.approx(0.0)
        assert meta_b["strength"] == pytest.approx(1.0)

    def test_strength_one_entry_b_weight_zero(self, make_conditioning, make_embedding_dict):
        """At s=1, text-only entry has zero weight → full concept."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=1.0)
        _, meta_a = result[0]
        _, meta_b = result[1]
        assert meta_a["strength"] == pytest.approx(1.0)
        assert meta_b["strength"] == pytest.approx(0.0)

    def test_concept_tokens_at_full_strength_in_entry_a(self, make_conditioning, make_embedding_dict):
        """Entry A should contain full-strength concept tokens (no scaling)."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        cond_a, _ = result[0]
        concept_tokens = cond_a[:, 32:, :]
        assert torch.allclose(concept_tokens, original.unsqueeze(0))

    def test_text_tokens_preserved_in_both_entries(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        cond_a, _ = result[0]
        cond_b, _ = result[1]
        assert torch.allclose(cond_a[:, :32, :], original_text)
        assert torch.allclose(cond_b[:, :32, :], original_text)

    def test_masks_extended_for_entry_a(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        _, meta_a = result[0]
        assert meta_a["cross_attn_mask"].shape[1] == 36

    def test_masks_unchanged_for_entry_b(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        _, meta_b = result[1]
        assert meta_b["cross_attn_mask"].shape[1] == 32

    def test_pooled_output_preserved(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_pooled = conditioning[0][1]["pooled_output"].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        _, meta_a = result[0]
        _, meta_b = result[1]
        assert torch.allclose(meta_a["pooled_output"], original_pooled)
        assert torch.allclose(meta_b["pooled_output"], original_pooled)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_output_dfg
        with pytest.raises(ValueError, match="doesn't match"):
            apply_output_dfg(conditioning, embedding, strength=0.5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_output_dfg.py -v`
Expected: All FAIL with `ImportError: cannot import name 'apply_output_dfg'`

- [ ] **Step 3: Implement `apply_output_dfg` in `scaling.py`**

Add after `make_dual_kv_attn1_patch`:

```python
def apply_output_dfg(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Create dual conditioning entries for output-level concept blending.

    Returns TWO conditioning entries in a single list:
      Entry A: text + concept tokens, metadata strength = s
      Entry B: text only, metadata strength = 1 - s

    ComfyUI's calc_cond_batch processes each entry separately (different
    seq lengths force separate model passes) and blends outputs weighted
    by the strength metadata. Standard CFG applies after blending.

    Result: concept contribution = cfg * s * (ε_concept - ε_text).
    Perfectly linear in s — no softmax in the scaling path.

    Cost: 50% compute increase (3 model passes vs 2 per step).
    """
    _validate_dims(conditioning, embedding)

    result = []
    num_concept = embedding["tokens"].shape[0]

    for cond_tensor, metadata in conditioning:
        # Entry A: text + concept tokens, weighted by strength
        meta_a = copy.deepcopy(metadata)
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)
        combined = torch.cat([cond_tensor.clone(), tokens], dim=1)
        meta_a["strength"] = strength
        _extend_masks(meta_a, num_concept, cond_tensor.device, cond_tensor.dtype)

        # Entry B: text only, weighted by (1 - strength)
        meta_b = copy.deepcopy(metadata)
        text_only = cond_tensor.clone()
        meta_b["strength"] = 1.0 - strength

        result.append((combined, meta_a))
        result.append((text_only, meta_b))

    return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_output_dfg.py -v`
Expected: All 14 tests PASS

- [ ] **Step 5: Add node class in `nodes.py`**

Add after `KinamixDualKVPatch`:

```python
class KinamixOutputDFG:
    """Output DFG — linear concept strength via multi-conditioning blend.

    Creates two conditioning entries that ComfyUI blends at the denoiser
    level. Concept contribution scales perfectly linearly with strength.
    No model patching — pure conditioning manipulation.

    strength=0.0  → pure text (concept entry has zero weight)
    strength=0.50 → 50/50 blend of concept and text model outputs
    strength=1.0  → full concept (text-only entry has zero weight)

    Cost: ~50% slower (extra model pass per step).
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
                    "default": 0.5, "min": 0.0, "max": 1.0,
                    "step": 0.05, "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        from .scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength)
        return (result,)
```

- [ ] **Step 6: Register node in `__init__.py`**

Add to imports:
```python
    KinamixOutputDFG,
```

Add to `NODE_CLASS_MAPPINGS`:
```python
    "KinamixOutputDFG": KinamixOutputDFG,
```

Add to `NODE_DISPLAY_NAME_MAPPINGS`:
```python
    "KinamixOutputDFG": "Kinamix Output DFG",
```

- [ ] **Step 7: Run all tests**

Run: `python3 -m pytest tests/test_output_dfg.py tests/test_dual_kv.py tests/test_gated_attn1.py tests/test_noise_corrupt.py -v`
Expected: All pass

- [ ] **Step 8: Commit**

```bash
git add scaling.py nodes.py __init__.py tests/test_output_dfg.py
git commit -m "feat: Output DFG — linear concept strength via multi-conditioning blend"
```

---

## Task 3: Corridor-Gated KV — Tests & Implementation

**Why third:** Most novel, most parameters to tune. Builds on Dual KV mechanism (validated in Task 1) but adds per-token gating based on distinctiveness from text-mean.

**Files:**
- Modify: `scaling.py` (add `prepare_corridor_kv`, `make_corridor_kv_attn1_patch`)
- Modify: `nodes.py` (add `KinamixCorridorKVApply`, `KinamixCorridorKVPatch`)
- Modify: `__init__.py` (register 2 new nodes)
- Create: `tests/test_corridor_kv.py`

### Design

Per-token KV gating where each concept token gets an individual strength based on cosine distance from text-mean direction. At low strength, only the most distinctive tokens (furthest from text-mean) get significant gate values. At high strength, all tokens pass through.

Two-part: `prepare_corridor_kv` computes per-token gates and stores them in metadata. `make_corridor_kv_attn1_patch` reads gates and applies per-token K+V scaling.

- [ ] **Step 1: Write failing tests for corridor prep and patch**

Create `tests/test_corridor_kv.py`:

```python
# tests/test_corridor_kv.py
"""Tests for Corridor-Gated KV — per-token distinctiveness gating on attn1."""

import torch
import pytest


class TestCorridorKVPrep:

    def test_concept_tokens_appended(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.5)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_metadata_has_gates(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.5)
        _, metadata = result[0]
        assert "kinamix_corridor_gates" in metadata
        assert metadata["kinamix_corridor_gates"].shape == (1, 4)

    def test_metadata_has_num_concept(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.5)
        _, metadata = result[0]
        assert metadata["kinamix_num_concept"] == 4

    def test_gates_bounded_zero_to_strength(self, make_conditioning, make_embedding_dict):
        """Gate values should never exceed the strength parameter."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        for s in [0.1, 0.3, 0.5, 0.8, 1.0]:
            result = prepare_corridor_kv(conditioning, embedding, strength=s)
            _, metadata = result[0]
            gates = metadata["kinamix_corridor_gates"]
            assert gates.min() >= -0.01, f"Gate below 0 at s={s}: {gates}"
            assert gates.max() <= s + 0.01, f"Gate exceeds strength={s}: {gates}"

    def test_strength_zero_gates_near_zero(self, make_conditioning, make_embedding_dict):
        """At s=0, all gates should be near zero (sigmoid output * 0)."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.0)
        _, metadata = result[0]
        gates = metadata["kinamix_corridor_gates"]
        assert gates.max() < 0.01, f"Gates should be ~0 at strength=0: {gates}"

    def test_strength_one_all_gates_high(self, make_conditioning, make_embedding_dict):
        """At s=1, all gates should be close to 1.0 (threshold=0 → all pass)."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=1.0)
        _, metadata = result[0]
        gates = metadata["kinamix_corridor_gates"]
        assert gates.min() > 0.5, f"All gates should be high at s=1.0: {gates}"

    def test_distinctive_tokens_gated_higher(self, make_conditioning, make_embedding_dict):
        """More distinctive tokens (further from text-mean) should get higher gates at mid-strength."""
        # Create tokens where token 0 is similar to text-mean and token 3 is very different
        text_direction = torch.randn(1, 3584)
        text_direction = text_direction / text_direction.norm()
        # Token 0: close to text-mean direction (low distinctiveness)
        token_close = text_direction.squeeze(0) * 3.0 + torch.randn(3584) * 0.1
        # Token 3: far from text-mean direction (high distinctiveness)
        token_far = torch.randn(3584) * 3.0  # random direction = far from text-mean

        tokens = torch.stack([token_close, torch.randn(3584), torch.randn(3584), token_far])
        # Create text conditioning that has text_direction as its mean
        text_cond = text_direction.expand(1, 32, 3584) * 3.0 + torch.randn(1, 32, 3584) * 0.3
        conditioning = [(text_cond, {"pooled_output": torch.randn(1, 3584)})]
        embedding = {
            "tokens": tokens, "method": "dsci", "name": "test",
            "encoder": None, "hidden_dim": 3584, "num_tokens": 4,
        }
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.5)
        _, metadata = result[0]
        gates = metadata["kinamix_corridor_gates"]
        # Token far from text (index 3) should have higher gate than token close (index 0)
        assert gates[0, 3] > gates[0, 0], f"Distinctive token should have higher gate: {gates}"

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.5)
        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import prepare_corridor_kv
        with pytest.raises(ValueError, match="doesn't match"):
            prepare_corridor_kv(conditioning, embedding, strength=0.5)


class TestCorridorKVPatch:

    def test_text_unchanged_3d(self):
        from scaling import make_corridor_kv_attn1_patch
        gates = torch.tensor([[0.2, 0.5, 0.8, 1.0]])
        patch_fn = make_corridor_kv_attn1_patch(num_concept=4, gates=gates)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_k_text = k[:, :-4, :].clone()
        original_v_text = v[:, :-4, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, :-4, :], original_k_text)
        assert torch.allclose(v_out[:, :-4, :], original_v_text)

    def test_per_token_scaling_3d(self):
        """Each concept token should be scaled by its individual gate value."""
        from scaling import make_corridor_kv_attn1_patch
        gates = torch.tensor([[0.2, 0.5, 0.8, 1.0]])
        patch_fn = make_corridor_kv_attn1_patch(num_concept=4, gates=gates)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_k = k[:, -4:, :].clone()
        original_v = v[:, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        # Each token scaled by its gate
        for t, g in enumerate([0.2, 0.5, 0.8, 1.0]):
            assert torch.allclose(k_out[:, -4+t, :], original_k[:, t, :] * g, atol=1e-6)
            assert torch.allclose(v_out[:, -4+t, :], original_v[:, t, :] * g, atol=1e-6)

    def test_4d_tensor_handling(self):
        from scaling import make_corridor_kv_attn1_patch
        gates = torch.tensor([[0.3, 0.7, 0.9, 1.0]])
        patch_fn = make_corridor_kv_attn1_patch(num_concept=4, gates=gates)
        q = torch.randn(1, 28, 40, 64)
        k = torch.randn(1, 28, 40, 64)
        v = torch.randn(1, 28, 40, 64)
        original_k_concept = k[:, :, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        # Gate [0.3] should scale token 0 by 0.3 across all heads
        assert torch.allclose(
            k_out[:, :, -4, :],
            original_k_concept[:, :, 0, :] * 0.3,
            atol=1e-6
        )
        # Text unchanged
        assert torch.allclose(k_out[:, :, :-4, :], k[:, :, :-4, :])

    def test_zero_gates_zero_output(self):
        from scaling import make_corridor_kv_attn1_patch
        gates = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
        patch_fn = make_corridor_kv_attn1_patch(num_concept=4, gates=gates)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, -4:, :], torch.zeros(1, 4, 64))
        assert torch.allclose(v_out[:, -4:, :], torch.zeros(1, 4, 64))

    def test_query_unchanged(self):
        from scaling import make_corridor_kv_attn1_patch
        gates = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
        patch_fn = make_corridor_kv_attn1_patch(num_concept=4, gates=gates)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_q = q.clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(q_out, original_q)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_corridor_kv.py -v`
Expected: All FAIL with `ImportError`

- [ ] **Step 3: Implement `prepare_corridor_kv` in `scaling.py`**

Add after `apply_output_dfg`:

```python
def prepare_corridor_kv(
    conditioning: list,
    embedding: dict,
    strength: float,
    temperature: float = 0.15,
) -> list:
    """Prepare conditioning for Corridor-Gated KV model patch.

    Computes per-token gates based on each concept token's "distinctiveness"
    — cosine distance from the text-mean direction. At low strength, only
    the most distinctive tokens (those encoding the most characteristic
    concept features) get significant gate values.

    Gate computation:
      1. Compute text-mean direction from conditioning
      2. Measure each concept token's cosine distance from text-mean
      3. Normalize distances to [0, 1]
      4. Apply corridor threshold: threshold = 1 - strength
      5. Sigmoid gate: sigmoid((dist - threshold) / temperature) * strength

    Must be paired with KinamixCorridorKVPatch on the model pathway.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        # Compute text-mean direction
        text_mean = cond_tensor.mean(dim=1, keepdim=True)  # [B, 1, D]

        # Per-token cosine distance from text-mean
        cos_sim = torch.nn.functional.cosine_similarity(
            tokens, text_mean, dim=-1
        )  # [B, num_concept]
        distances = 1.0 - cos_sim  # higher = more distinctive

        # Normalize to [0, 1]
        dist_max = distances.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
        dist_normalized = distances / dist_max

        # Corridor gate: threshold = (1 - strength)
        threshold = 1.0 - strength
        gates = torch.sigmoid(
            (dist_normalized - threshold) / temperature
        ) * strength  # [B, num_concept]

        combined = torch.cat([cond_tensor, tokens], dim=1)

        metadata["kinamix_num_concept"] = num_concept
        metadata["kinamix_corridor_gates"] = gates

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result
```

- [ ] **Step 4: Implement `make_corridor_kv_attn1_patch` in `scaling.py`**

Add after `prepare_corridor_kv`:

```python
def make_corridor_kv_attn1_patch(num_concept: int, gates: torch.Tensor):
    """Create an attn1 patch with per-token K+V gating.

    Each concept token is scaled by its individual gate value (computed
    from distinctiveness in prepare_corridor_kv). More distinctive tokens
    get higher gates, so the most characteristic concept features appear
    first as strength increases.

    Args:
        num_concept: Number of concept token positions at end of sequence
        gates: [B, num_concept] per-token gate values

    Handles both 3D [B, seq, D] and 4D [B, heads, seq, D] tensors.
    """
    def patch(q, k, v, extra_options):
        k = k.clone()
        v = v.clone()

        if k.ndim == 4:
            # [B, heads, seq, D] — gates need shape [1, 1, num_concept, 1]
            g = gates.view(gates.shape[0], 1, num_concept, 1)
            k[:, :, -num_concept:, :] *= g
            v[:, :, -num_concept:, :] *= g
        else:
            # [B, seq, D] — gates need shape [1, num_concept, 1]
            g = gates.view(gates.shape[0], num_concept, 1)
            k[:, -num_concept:, :] *= g
            v[:, -num_concept:, :] *= g

        return (q, k, v)

    return patch
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_corridor_kv.py -v`
Expected: All 14 tests PASS

- [ ] **Step 6: Add node classes in `nodes.py`**

Add after `KinamixOutputDFG`:

```python
class KinamixCorridorKVApply:
    """Corridor KV Apply — per-token distinctiveness gating.

    Each concept token gets an individual gate based on how different it is
    from the text conditioning. At low strength, only the most distinctive
    tokens pass through (e.g., color grading before texture).
    Must be paired with Kinamix Corridor KV Patch on the model pathway.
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
                    "default": 0.5, "min": 0.0, "max": 1.0,
                    "step": 0.05, "round": 0.01,
                }),
            },
            "optional": {
                "temperature": ("FLOAT", {
                    "default": 0.15, "min": 0.01, "max": 1.0,
                    "step": 0.05, "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength, temperature=0.15):
        from .scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength, temperature)
        return (result,)


class KinamixCorridorKVPatch:
    """Corridor KV Model Patch — per-token K+V gating on attn1.

    Reads per-token gates from conditioning metadata (set by Corridor KV Apply)
    and scales each concept token's K and V vectors individually.
    Most distinctive concept features appear first as strength increases.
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
        from .scaling import make_corridor_kv_attn1_patch

        _, metadata = conditioning[0]
        num_concept = metadata.get("kinamix_num_concept", 0)
        gates = metadata.get("kinamix_corridor_gates", None)

        if num_concept == 0 or gates is None:
            print("[Kinamix Corridor KV] Warning: no concept tokens or gates found. "
                  "Use Kinamix Corridor KV Apply first.")
            return (model,)

        print(f"[Kinamix Corridor KV] Patching attn1: {num_concept} concept tokens, "
              f"gates={gates.squeeze().tolist()}")

        patched = model.clone()
        patch_fn = make_corridor_kv_attn1_patch(num_concept, gates)
        patched.set_model_attn1_patch(patch_fn)

        return (patched,)
```

- [ ] **Step 7: Register nodes in `__init__.py`**

Add to imports:
```python
    KinamixCorridorKVApply,
    KinamixCorridorKVPatch,
```

Add to `NODE_CLASS_MAPPINGS`:
```python
    "KinamixCorridorKVApply": KinamixCorridorKVApply,
    "KinamixCorridorKVPatch": KinamixCorridorKVPatch,
```

Add to `NODE_DISPLAY_NAME_MAPPINGS`:
```python
    "KinamixCorridorKVApply": "Kinamix Corridor KV Apply",
    "KinamixCorridorKVPatch": "Kinamix Corridor KV Patch",
```

- [ ] **Step 8: Run all tests**

Run: `python3 -m pytest tests/test_corridor_kv.py tests/test_dual_kv.py tests/test_output_dfg.py tests/test_gated_attn1.py tests/test_noise_corrupt.py tests/test_v_only.py tests/test_apply.py -v`
Expected: All pass

- [ ] **Step 9: Commit**

```bash
git add scaling.py nodes.py __init__.py tests/test_corridor_kv.py
git commit -m "feat: Corridor-Gated KV — per-token distinctiveness gating on attn1"
```

---

## Task 4: Update Research Log

**Files:**
- Modify: `docs/research-log.md`

- [ ] **Step 1: Add experiment entries for the three new strategies**

Append to the experiment log in `docs/research-log.md`:

```markdown
### Experiment 12: Dual KV Scaling on attn1 (2026-04-04)
- **Method:** Scale BOTH K and V vectors for concept tokens by strength in attn1
- **Where:** Model patch — attn1_patch (joint attention, MMDiT compatible)
- **Mechanism:** `k_concept *= s`, `v_concept *= s` → concept contribution ≈ s × f(s) where f(s) is softmax response
- **Key insight:** K-only (Exp 11) left ~13% residual via uniform attention on full-strength V. Dual KV creates double suppression: at s=0, V=0 guarantees exactly zero concept contribution regardless of attention routing.
- **Expected curve:** s² compression at low end (0-0.25 may compress to near-baseline). Linear response near s=1.
- **Risk:** Low-end compression. Potential fix: power curve `effective = s^(1/curve)` to expand low end.
- **Status:** AWAITING TEST
- **Nodes:** Kinamix Dual KV Apply + Kinamix Dual KV Patch

### Experiment 13: Output DFG via Multi-Conditioning (2026-04-04)
- **Method:** Two conditioning entries — text+concept (weight=s) and text-only (weight=1-s) — blended by ComfyUI's calc_cond_batch at denoiser level
- **Where:** Conditioning manipulation (no model patch)
- **Mechanism:** `ε_blended = s * ε_concept + (1-s) * ε_text`, then standard CFG. Concept contribution = `cfg * s * (ε_concept - ε_text)` — perfectly linear in s.
- **Key insight:** No softmax anywhere in our scaling path. The model internally uses softmax, but we interpolate model OUTPUTS, not inputs.
- **Cost:** 50% compute increase (3 model passes per step vs 2)
- **Risk:** Depends on ComfyUI's calc_cond_batch behavior with different-length conditioning entries. Metadata "strength" key may not behave as expected.
- **Status:** AWAITING TEST
- **Node:** Kinamix Output DFG

### Experiment 14: Corridor-Gated KV (2026-04-04)
- **Method:** Per-token K+V gating where each concept token's gate is based on cosine distance from text-mean (distinctiveness)
- **Where:** Model patch — attn1_patch (joint attention, MMDiT compatible)
- **Mechanism:** Most distinctive tokens (color grading, film grain) activate first; generic tokens (scene composition) only at high strength. Creates natural feature priority ordering.
- **Key insight:** With 5 tokens, uniform KV treats them identically. But concept tokens encode different aspects — some distinctive, some overlapping with text. Corridor gating reveals concept features in order of distinctiveness.
- **Parameters:** temperature=0.15 (sigmoid sharpness), strength controls corridor width
- **Risk:** With only 5 tokens, threshold computation is coarse. Most distinctive ≠ most perceptually important (depends on DSCI training distribution).
- **Status:** AWAITING TEST
- **Nodes:** Kinamix Corridor KV Apply + Kinamix Corridor KV Patch
```

- [ ] **Step 2: Commit**

```bash
git add docs/research-log.md
git commit -m "docs: add experiments 12-14 (Dual KV, Output DFG, Corridor KV)"
```
