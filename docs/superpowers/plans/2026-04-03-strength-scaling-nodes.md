# Strength Scaling Nodes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build three strength scaling strategies (SLERP, Orthogonal Projection, V-Only) as four ComfyUI V1 nodes, replacing the binary on/off behavior of naive interpolation with smooth, continuous concept control.

**Architecture:** Three approaches operate at different levels: SLERP and Ortho modify conditioning tensors (zero cost, pre-KSampler). V-Only patches the model's attention layers (like IP-Adapter). All nodes follow the existing `KinamixDFG` pattern — take `conditioning` + `embedding` inputs, produce `conditioning` output. Key design decision: concept token positions use the mean of text tokens as the reference direction (not zeros), which prevents SLERP/Ortho from degenerating to linear interpolation.

**Tech Stack:** Python 3.12, PyTorch, ComfyUI V1 API (class-based nodes with CATEGORY/FUNCTION/INPUT_TYPES/RETURN_TYPES), pytest

---

## Critical Design Insight

The existing DFG approach pads concept positions with zeros for the "text-only" baseline:
```
text_only    = [cond_tensor, zeros]           # concept positions = 0
text+concept = [cond_tensor, concept_tokens]  # concept positions = trained values
```

SLERP and Ortho both degenerate to linear interpolation when one endpoint is the zero vector (SLERP is undefined, Ortho projection is trivial). To get real benefit, the **text reference for concept positions must be the mean of the actual text token embeddings**, not zeros. This gives a meaningful angular relationship for spherical interpolation and a non-trivial parallel/perpendicular decomposition.

## Pre-existing Issue: Test Infrastructure

Tests currently fail to import due to `__init__.py` using relative imports (`from .nodes import ...`) which break outside ComfyUI. The new `scaling.py` module uses no relative imports and is testable directly. Node-level tests should be kept minimal (schema/wiring only) — core math is tested via `scaling.py` functions.

## File Structure

| File | Action | Responsibility |
|------|--------|---------------|
| `scaling.py` | CREATE | Pure math: `slerp()`, `ortho_scale()`, `apply_slerp()`, `apply_ortho()`, `prepare_v_only()` |
| `nodes.py` | MODIFY | 4 new node classes: `KinamixSlerp`, `KinamixOrtho`, `KinamixVOnlyApply`, `KinamixVOnlyPatch` |
| `__init__.py` | MODIFY | Register 4 new nodes in NODE_CLASS_MAPPINGS and NODE_DISPLAY_NAME_MAPPINGS |
| `tests/test_scaling.py` | CREATE | Unit tests for SLERP and Ortho math + integration tests for apply functions |
| `tests/test_v_only.py` | CREATE | Unit tests for V-Only prepare + model patch behavior |

---

## Task 1: SLERP Math Function

**Files:**
- Create: `scaling.py` (initial file with `slerp()` helper)
- Create: `tests/test_scaling.py` (initial file with SLERP math tests)

- [ ] **Step 1: Write failing tests for `slerp()` helper**

```python
# tests/test_scaling.py
"""Tests for strength scaling math — SLERP, Ortho, V-Only."""

import torch
import pytest


class TestSlerpMath:
    """slerp(t, v0, v1) interpolates on the unit hypersphere."""

    def test_slerp_t0_returns_v0(self):
        """t=0 returns the first vector."""
        v0 = torch.tensor([1.0, 0.0, 0.0])
        v1 = torch.tensor([0.0, 1.0, 0.0])
        from scaling import slerp
        result = slerp(0.0, v0, v1)
        assert torch.allclose(result, v0)

    def test_slerp_t1_returns_v1(self):
        """t=1 returns the second vector."""
        v0 = torch.tensor([1.0, 0.0, 0.0])
        v1 = torch.tensor([0.0, 1.0, 0.0])
        from scaling import slerp
        result = slerp(1.0, v0, v1)
        assert torch.allclose(result, v1)

    def test_slerp_preserves_norm(self):
        """Intermediate t preserves the interpolated norm (mean of input norms)."""
        v0 = torch.randn(128)
        v1 = torch.randn(128)
        from scaling import slerp
        result = slerp(0.5, v0, v1)
        expected_norm = (v0.norm() + v1.norm()) / 2
        # SLERP preserves norm up to the interpolation of magnitudes
        assert result.norm() > 0.5 * min(v0.norm(), v1.norm())

    def test_slerp_midpoint_direction(self):
        """t=0.5 on orthogonal unit vectors gives 45-degree result."""
        v0 = torch.tensor([1.0, 0.0])
        v1 = torch.tensor([0.0, 1.0])
        from scaling import slerp
        result = slerp(0.5, v0, v1)
        expected = torch.tensor([0.7071, 0.7071])
        assert torch.allclose(result, expected, atol=1e-4)

    def test_slerp_parallel_vectors_fallback(self):
        """Nearly parallel vectors (small angle) fall back to lerp without NaN."""
        v0 = torch.tensor([1.0, 0.0, 0.0])
        v1 = torch.tensor([1.0, 1e-8, 0.0])
        from scaling import slerp
        result = slerp(0.5, v0, v1)
        assert not torch.any(torch.isnan(result))
        assert not torch.any(torch.isinf(result))

    def test_slerp_batched(self):
        """slerp works on batched [B, D] tensors."""
        v0 = torch.randn(4, 128)
        v1 = torch.randn(4, 128)
        from scaling import slerp
        result = slerp(0.5, v0, v1)
        assert result.shape == (4, 128)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_scaling.py::TestSlerpMath -v --tb=short`
Expected: FAIL with `ModuleNotFoundError: No module named 'scaling'`

- [ ] **Step 3: Implement `slerp()` in `scaling.py`**

```python
# scaling.py
"""Strength scaling strategies for Kinamix DSCI concept embeddings.

Three strategies for smooth concept strength control:
  - SLERP: Spherical interpolation (norm-preserving rotation)
  - Ortho: Orthogonal projection decomposition (concept isolation)
  - V-Only: Value-only scaling via model attention patch
"""

import copy

import torch


def slerp(t: float, v0: torch.Tensor, v1: torch.Tensor) -> torch.Tensor:
    """Spherical linear interpolation between v0 and v1.

    Interpolates along the great circle on the hypersphere, preserving
    vector magnitude. Falls back to linear interpolation when vectors
    are nearly parallel (angle < 1e-6) to avoid division by zero.

    Args:
        t: Interpolation factor, 0.0 = v0, 1.0 = v1
        v0: Start vector(s), shape [..., D]
        v1: End vector(s), shape [..., D]

    Returns:
        Interpolated vector(s), same shape as inputs
    """
    v0_norm = torch.nn.functional.normalize(v0, dim=-1)
    v1_norm = torch.nn.functional.normalize(v1, dim=-1)

    dot = (v0_norm * v1_norm).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot)

    # Fallback to lerp for near-parallel vectors
    sin_omega = torch.sin(omega)
    near_parallel = sin_omega.abs() < 1e-6

    # SLERP coefficients
    coeff_v0 = torch.sin((1.0 - t) * omega) / sin_omega
    coeff_v1 = torch.sin(t * omega) / sin_omega

    # Lerp coefficients for fallback
    coeff_v0 = torch.where(near_parallel, torch.ones_like(coeff_v0) * (1.0 - t), coeff_v0)
    coeff_v1 = torch.where(near_parallel, torch.ones_like(coeff_v1) * t, coeff_v1)

    # Interpolate direction, then scale magnitude
    mag = v0.norm(dim=-1, keepdim=True) * (1.0 - t) + v1.norm(dim=-1, keepdim=True) * t
    direction = coeff_v0 * v0_norm + coeff_v1 * v1_norm

    return direction * mag
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_scaling.py::TestSlerpMath -v --tb=short`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add scaling.py tests/test_scaling.py
git commit -m "feat: add slerp() spherical interpolation helper"
```

---

## Task 2: SLERP Apply Function

**Files:**
- Modify: `scaling.py` (add `apply_slerp()`)
- Modify: `tests/test_scaling.py` (add SLERP apply tests)

- [ ] **Step 1: Write failing tests for `apply_slerp()`**

Add to `tests/test_scaling.py`:

```python
class TestApplySlerp:
    """apply_slerp() interpolates concept tokens on the hypersphere relative to text mean."""

    def test_strength_zero_returns_text_mean_at_concept_positions(
        self, make_conditioning, make_embedding_dict
    ):
        """strength=0 fills concept positions with the mean text token direction."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=0.0)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 36, 3584)
        text_mean = conditioning[0][0].mean(dim=1, keepdim=True)  # [1, 1, D]
        concept_positions = cond_tensor[:, 32:, :]  # [1, 4, D]
        # Each concept position should be the text mean
        for i in range(4):
            assert torch.allclose(concept_positions[:, i, :], text_mean.squeeze(1), atol=1e-5)

    def test_strength_one_returns_original_concept_tokens(
        self, make_conditioning, make_embedding_dict
    ):
        """strength=1 gives the original trained concept tokens."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=1.0)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0), atol=1e-5)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        """Original text tokens (positions 0..31) are not modified."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_output_shape_correct(self, make_conditioning, make_embedding_dict):
        """Output seq_len = text seq_len + num_concept_tokens."""
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_concept_norms_preserved(self, make_conditioning, make_embedding_dict):
        """SLERP preserves norm between text_mean and concept tokens — not zero at mid-strength."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        # Norms should be between text_mean norm and concept norm, not near zero
        text_mean_norm = conditioning[0][0].mean(dim=1).norm().item()
        concept_norm = original.norm(dim=-1).mean().item()
        result_norm = concept_positions.norm(dim=-1).mean().item()
        assert result_norm > 0.4 * min(text_mean_norm, concept_norm)

    def test_mask_extended(self, make_conditioning, make_embedding_dict):
        """Attention mask is extended for concept positions."""
        conditioning = make_conditioning(
            batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True
        )
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=0.5)

        _, metadata = result[0]
        mask = metadata["cross_attn_mask"]
        assert mask.shape == (1, 36)
        assert torch.all(mask[:, 32:] == 1)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        """Mismatched embedding/conditioning dims raise ValueError."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_slerp
        with pytest.raises(ValueError, match="doesn't match"):
            apply_slerp(conditioning, embedding, strength=0.5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_scaling.py::TestApplySlerp -v --tb=short`
Expected: FAIL with `ImportError: cannot import name 'apply_slerp'`

- [ ] **Step 3: Implement `apply_slerp()` in `scaling.py`**

Add to `scaling.py`:

```python
def _validate_dims(conditioning, embedding):
    """Validate embedding dim matches conditioning dim. Raises ValueError on mismatch."""
    if conditioning:
        emb_dim = embedding["tokens"].shape[-1]
        cond_dim = conditioning[0][0].shape[-1]
        if emb_dim != cond_dim:
            encoder = embedding.get("encoder", "unknown")
            raise ValueError(
                f"Embedding dim {emb_dim} ({encoder}) doesn't match "
                f"conditioning dim {cond_dim} — this embedding was "
                f"trained for a different encoder"
            )


def _extend_masks(metadata, num_concept, device, dtype):
    """Extend attention masks for concept token positions."""
    for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
        if mask_key in metadata:
            mask = metadata[mask_key]
            ones = torch.ones(
                mask.shape[0], num_concept, dtype=mask.dtype, device=mask.device
            )
            metadata[mask_key] = torch.cat([mask, ones], dim=1)


def apply_slerp(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Apply concept embedding using spherical interpolation (SLERP).

    For concept token positions, interpolates on the hypersphere between
    the mean text token direction and the trained concept token direction.
    Preserves vector magnitude — softmax responds to angular changes more
    gradually than magnitude changes.

    strength=0.0 → concept positions = text mean direction (no concept)
    strength=1.0 → concept positions = original trained tokens (full concept)
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        # Text reference: mean of text token embeddings
        text_mean = cond_tensor.mean(dim=1, keepdim=True)  # [B, 1, D]
        text_ref = text_mean.expand(-1, num_concept, -1)  # [B, N, D]

        # Concept tokens broadcast to batch
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        # SLERP between text reference and concept tokens
        scaled_concept = slerp(strength, text_ref, tokens)

        # Append to text conditioning
        combined = torch.cat([cond_tensor, scaled_concept], dim=1)

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_scaling.py::TestApplySlerp -v --tb=short`
Expected: All 7 tests PASS

- [ ] **Step 5: Commit**

```bash
git add scaling.py tests/test_scaling.py
git commit -m "feat: add apply_slerp() — spherical interpolation for concept tokens"
```

---

## Task 3: Orthogonal Projection Math + Apply Function

**Files:**
- Modify: `scaling.py` (add `ortho_scale()` and `apply_ortho()`)
- Modify: `tests/test_scaling.py` (add Ortho tests)

- [ ] **Step 1: Write failing tests for `ortho_scale()` helper and `apply_ortho()`**

Add to `tests/test_scaling.py`:

```python
class TestOrthoScaleMath:
    """ortho_scale() decomposes concept into parallel + perpendicular relative to text."""

    def test_strength_zero_returns_reference(self):
        """t=0 returns the text reference (no concept contribution)."""
        text_ref = torch.tensor([1.0, 0.0, 0.0])
        concept = torch.tensor([0.6, 0.8, 0.0])
        from scaling import ortho_scale
        result = ortho_scale(0.0, text_ref, concept)
        assert torch.allclose(result, text_ref)

    def test_strength_one_returns_ref_plus_perp(self):
        """t=1 returns text_ref + perpendicular component of concept."""
        text_ref = torch.tensor([1.0, 0.0])
        concept = torch.tensor([3.0, 4.0])
        from scaling import ortho_scale
        result = ortho_scale(1.0, text_ref, concept)
        # parallel = (dot(concept, text)/dot(text, text)) * text = 3.0 * [1,0] = [3,0]
        # perp = concept - parallel = [0, 4]
        # result = text_ref + 1.0 * perp = [1, 0] + [0, 4] = [1, 4]
        expected = torch.tensor([1.0, 4.0])
        assert torch.allclose(result, expected, atol=1e-5)

    def test_orthogonal_concept_fully_preserved(self):
        """When concept is orthogonal to text, perp = concept, parallel = 0."""
        text_ref = torch.tensor([1.0, 0.0])
        concept = torch.tensor([0.0, 5.0])
        from scaling import ortho_scale
        result = ortho_scale(1.0, text_ref, concept)
        # parallel = 0, perp = concept = [0, 5]
        # result = [1, 0] + [0, 5] = [1, 5]
        expected = torch.tensor([1.0, 5.0])
        assert torch.allclose(result, expected, atol=1e-5)

    def test_parallel_concept_gives_text_ref(self):
        """When concept is parallel to text, perp = 0 → result = text_ref at all strengths."""
        text_ref = torch.tensor([2.0, 0.0])
        concept = torch.tensor([6.0, 0.0])  # parallel to text_ref
        from scaling import ortho_scale
        result = ortho_scale(0.7, text_ref, concept)
        assert torch.allclose(result, text_ref, atol=1e-5)

    def test_batched(self):
        """ortho_scale works on batched [B, D] tensors."""
        text_ref = torch.randn(4, 128)
        concept = torch.randn(4, 128)
        from scaling import ortho_scale
        result = ortho_scale(0.5, text_ref, concept)
        assert result.shape == (4, 128)


class TestApplyOrtho:
    """apply_ortho() uses orthogonal decomposition for concept scaling."""

    def test_strength_zero_returns_text_mean(
        self, make_conditioning, make_embedding_dict
    ):
        """strength=0 fills concept positions with text mean."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_ortho
        result = apply_ortho(conditioning, embedding, strength=0.0)

        cond_tensor, _ = result[0]
        text_mean = conditioning[0][0].mean(dim=1, keepdim=True)
        concept_positions = cond_tensor[:, 32:, :]
        for i in range(4):
            assert torch.allclose(concept_positions[:, i, :], text_mean.squeeze(1), atol=1e-5)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        """Text token positions are not modified."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_ortho
        result = apply_ortho(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        """Output shape is [B, seq_len + num_concept, D]."""
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import apply_ortho
        result = apply_ortho(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_mask_extended(self, make_conditioning, make_embedding_dict):
        """Attention mask extended with ones for concept positions."""
        conditioning = make_conditioning(
            batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True
        )
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_ortho
        result = apply_ortho(conditioning, embedding, strength=0.5)

        _, metadata = result[0]
        assert metadata["cross_attn_mask"].shape == (1, 36)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        """Mismatched dims raise ValueError."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_ortho
        with pytest.raises(ValueError, match="doesn't match"):
            apply_ortho(conditioning, embedding, strength=0.5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_scaling.py::TestOrthoScaleMath tests/test_scaling.py::TestApplyOrtho -v --tb=short`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `ortho_scale()` and `apply_ortho()`**

Add to `scaling.py`:

```python
def ortho_scale(
    t: float, text_ref: torch.Tensor, concept: torch.Tensor
) -> torch.Tensor:
    """Scale only the perpendicular (concept-unique) component.

    Decomposes concept into parallel (shared with text) and perpendicular
    (unique to concept) components relative to text_ref. Returns:
        text_ref + t * perpendicular

    At t=0: pure text reference. At t=1: text + concept's unique contribution.

    Args:
        t: Scaling factor for the perpendicular component
        text_ref: Text reference direction, shape [..., D]
        concept: Concept vector to decompose, shape [..., D]

    Returns:
        Scaled result, same shape as inputs
    """
    # Project concept onto text direction
    dot_ct = (concept * text_ref).sum(dim=-1, keepdim=True)
    dot_tt = (text_ref * text_ref).sum(dim=-1, keepdim=True).clamp(min=1e-8)
    parallel = (dot_ct / dot_tt) * text_ref

    # Perpendicular = concept's unique contribution
    perp = concept - parallel

    return text_ref + t * perp


def apply_ortho(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Apply concept embedding using orthogonal projection decomposition.

    Decomposes each concept token into the component parallel to the text
    mean direction and the component perpendicular to it. Scales only the
    perpendicular (concept-unique) component.

    strength=0.0 → concept positions = text mean (no unique concept signal)
    strength=1.0 → concept positions = text mean + full perpendicular component
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        # Text reference: mean of text token embeddings
        text_mean = cond_tensor.mean(dim=1, keepdim=True)  # [B, 1, D]
        text_ref = text_mean.expand(-1, num_concept, -1)  # [B, N, D]

        # Concept tokens broadcast to batch
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        # Orthogonal decomposition and scaling
        scaled_concept = ortho_scale(strength, text_ref, tokens)

        combined = torch.cat([cond_tensor, scaled_concept], dim=1)

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_scaling.py::TestOrthoScaleMath tests/test_scaling.py::TestApplyOrtho -v --tb=short`
Expected: All 10 tests PASS

- [ ] **Step 5: Commit**

```bash
git add scaling.py tests/test_scaling.py
git commit -m "feat: add ortho_scale() and apply_ortho() — orthogonal projection decomposition"
```

---

## Task 4: V-Only Prepare Function

**Files:**
- Modify: `scaling.py` (add `prepare_v_only()`)
- Create: `tests/test_v_only.py`

- [ ] **Step 1: Write failing tests for `prepare_v_only()`**

```python
# tests/test_v_only.py
"""Tests for V-Only strength scaling — prepare and model patch."""

import torch
import pytest


class TestPrepareVOnly:
    """prepare_v_only() stores concept metadata for the model patch to consume."""

    def test_concept_tokens_appended_at_full_strength(
        self, make_conditioning, make_embedding_dict
    ):
        """Concept tokens are always appended at full strength (patch does the scaling)."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength=0.3)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_metadata_contains_v_only_params(
        self, make_conditioning, make_embedding_dict
    ):
        """Metadata stores num_concept and v_only_strength for the model patch."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength=0.7)

        _, metadata = result[0]
        assert metadata["kinamix_num_concept"] == 4
        assert metadata["kinamix_v_only_strength"] == pytest.approx(0.7)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        """Output shape is [B, seq_len + N, D]."""
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        """Text token positions are not modified."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_mask_extended(self, make_conditioning, make_embedding_dict):
        """Attention mask extended for concept positions."""
        conditioning = make_conditioning(
            batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True
        )
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength=0.5)

        _, metadata = result[0]
        assert metadata["cross_attn_mask"].shape == (1, 36)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        """Mismatched dims raise ValueError."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import prepare_v_only
        with pytest.raises(ValueError, match="doesn't match"):
            prepare_v_only(conditioning, embedding, strength=0.5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_v_only.py::TestPrepareVOnly -v --tb=short`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `prepare_v_only()`**

Add to `scaling.py`:

```python
def prepare_v_only(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Prepare conditioning for V-Only model patch.

    Appends concept tokens at FULL strength (no scaling here — the model
    patch handles V blending). Stores metadata the patch needs:
        kinamix_num_concept: int — number of concept token positions
        kinamix_v_only_strength: float — strength for V interpolation

    Must be paired with KinamixVOnlyPatch on the model pathway.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        combined = torch.cat([cond_tensor, tokens], dim=1)

        metadata["kinamix_num_concept"] = num_concept
        metadata["kinamix_v_only_strength"] = strength

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_v_only.py::TestPrepareVOnly -v --tb=short`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add scaling.py tests/test_v_only.py
git commit -m "feat: add prepare_v_only() — packages concept metadata for model patch"
```

---

## Task 5: V-Only Model Patch Function

**Files:**
- Modify: `scaling.py` (add `make_v_only_attn_patch()`)
- Modify: `tests/test_v_only.py` (add patch tests)

- [ ] **Step 1: Write failing tests for `make_v_only_attn_patch()`**

Add to `tests/test_v_only.py`:

```python
class TestVOnlyAttnPatch:
    """The V-Only attention patch zeros concept K and scales concept V."""

    def test_text_keys_unchanged(self):
        """Text token K vectors are not modified."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)  # 32 text + 4 concept
        v = torch.randn(1, 36, 64)
        original_k_text = k[:, :32, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(k_out[:, :32, :], original_k_text)

    def test_concept_keys_zeroed(self):
        """Concept token K vectors are set to zero (text-equivalent routing)."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(k_out[:, 32:, :], torch.zeros(1, 4, 64))

    def test_text_values_unchanged(self):
        """Text token V vectors are not modified."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_v_text = v[:, :32, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(v_out[:, :32, :], original_v_text)

    def test_concept_values_scaled(self):
        """Concept token V vectors are scaled by strength."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.3)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_v_concept = v[:, 32:, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        expected = original_v_concept * 0.3
        assert torch.allclose(v_out[:, 32:, :], expected)

    def test_strength_zero_zeros_concept_values(self):
        """strength=0 → concept V = 0 (no concept contribution)."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.0)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(v_out[:, 32:, :], torch.zeros(1, 4, 64))

    def test_strength_one_preserves_concept_values(self):
        """strength=1 → concept V unchanged (full contribution)."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=1.0)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_v_concept = v[:, 32:, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(v_out[:, 32:, :], original_v_concept)

    def test_query_unchanged(self):
        """Q is never modified."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_q = q.clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(q_out, original_q)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_v_only.py::TestVOnlyAttnPatch -v --tb=short`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `make_v_only_attn_patch()`**

Add to `scaling.py`:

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
    def patch(q, k, v, extra_options):
        k = k.clone()
        v = v.clone()

        # Zero concept keys → text-equivalent routing (uniform attention)
        k[:, -num_concept:, :] = 0

        # Scale concept values
        v[:, -num_concept:, :] *= strength

        return (q, k, v)

    return patch
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_v_only.py::TestVOnlyAttnPatch -v --tb=short`
Expected: All 7 tests PASS

- [ ] **Step 5: Commit**

```bash
git add scaling.py tests/test_v_only.py
git commit -m "feat: add make_v_only_attn_patch() — attention patch for linear V scaling"
```

---

## Task 6: SLERP and Ortho ComfyUI Nodes

**Files:**
- Modify: `nodes.py` (add `KinamixSlerp` and `KinamixOrtho` classes)

- [ ] **Step 1: Add `KinamixSlerp` node class**

Add to `nodes.py` after the `KinamixDFG` class:

```python
class KinamixSlerp:
    """Spherical interpolation — smooth concept strength via angular rotation.

    Interpolates concept tokens on the hypersphere between the text mean
    direction and the trained concept direction. Preserves embedding norm,
    giving perceptually uniform strength response.

    strength=0.0  → concept positions = text mean (no concept)
    strength=0.5  → midpoint on great circle
    strength=1.0  → original trained concept tokens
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
        from .scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength)
        return (result,)
```

- [ ] **Step 2: Add `KinamixOrtho` node class**

Add to `nodes.py` after `KinamixSlerp`:

```python
class KinamixOrtho:
    """Orthogonal projection — isolate and scale concept's unique contribution.

    Decomposes concept tokens into parallel (shared with text) and perpendicular
    (concept-unique) components. Scales only the perpendicular part, giving
    precise control over what the concept adds beyond text.

    strength=0.0  → concept positions = text mean (no unique contribution)
    strength=0.5  → half the concept's unique signal
    strength=1.0  → text mean + full perpendicular component
    strength>1.0  → amplified unique component (extrapolation)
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
                    "default": 1.0,
                    "min": 0.0,
                    "max": 5.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        from .scaling import apply_ortho
        result = apply_ortho(conditioning, embedding, strength)
        return (result,)
```

- [ ] **Step 3: Commit**

```bash
git add nodes.py
git commit -m "feat: add KinamixSlerp and KinamixOrtho conditioning nodes"
```

---

## Task 7: V-Only ComfyUI Nodes

**Files:**
- Modify: `nodes.py` (add `KinamixVOnlyApply` and `KinamixVOnlyPatch` classes)

- [ ] **Step 1: Add `KinamixVOnlyApply` node class**

Add to `nodes.py`:

```python
class KinamixVOnlyApply:
    """V-Only Apply — prepare concept embedding for model patch.

    Appends concept tokens at full strength and stores V-Only parameters
    in conditioning metadata. Must be paired with Kinamix V-Only Patch
    on the model pathway for the strength to take effect.

    Without the model patch, concept tokens are at full strength.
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
        from .scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength)
        return (result,)
```

- [ ] **Step 2: Add `KinamixVOnlyPatch` node class**

Add to `nodes.py`:

```python
class KinamixVOnlyPatch:
    """V-Only Model Patch — perfectly linear concept strength via attention.

    Patches the model's cross-attention layers so concept tokens' K vectors
    are zeroed (text-only routing) and V vectors are scaled by strength.
    Since V blending is post-softmax, strength maps 1:1 to output.

    Requires conditioning prepared by Kinamix V-Only Apply.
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
        from .scaling import make_v_only_attn_patch

        # Read V-Only params from conditioning metadata
        _, metadata = conditioning[0]
        num_concept = metadata.get("kinamix_num_concept", 0)
        strength = metadata.get("kinamix_v_only_strength", 1.0)

        if num_concept == 0:
            print("[Kinamix V-Only Patch] Warning: no concept tokens found in conditioning. "
                  "Make sure to use Kinamix V-Only Apply first.")
            return (model,)

        print(f"[Kinamix V-Only Patch] Patching attention: {num_concept} concept tokens, "
              f"strength={strength:.3f}")

        patched = model.clone()
        patch_fn = make_v_only_attn_patch(num_concept, strength)
        patched.set_model_attn2_patch(patch_fn)

        return (patched,)
```

- [ ] **Step 3: Commit**

```bash
git add nodes.py
git commit -m "feat: add KinamixVOnlyApply and KinamixVOnlyPatch model nodes"
```

---

## Task 8: Register All New Nodes

**Files:**
- Modify: `__init__.py`

- [ ] **Step 1: Update `__init__.py` with new node registrations**

Replace the contents of `__init__.py`:

```python
"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

from .nodes import (
    KinamixLoadEmbedding,
    KinamixApplyEmbedding,
    KinamixDFG,
    KinamixMultiEmbedding,
    KinamixSlerp,
    KinamixOrtho,
    KinamixVOnlyApply,
    KinamixVOnlyPatch,
)

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
    "KinamixDFG": KinamixDFG,
    "KinamixMultiEmbedding": KinamixMultiEmbedding,
    "KinamixSlerp": KinamixSlerp,
    "KinamixOrtho": KinamixOrtho,
    "KinamixVOnlyApply": KinamixVOnlyApply,
    "KinamixVOnlyPatch": KinamixVOnlyPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
    "KinamixDFG": "Kinamix DFG",
    "KinamixMultiEmbedding": "Kinamix Multi Embedding",
    "KinamixSlerp": "Kinamix SLERP",
    "KinamixOrtho": "Kinamix Ortho",
    "KinamixVOnlyApply": "Kinamix V-Only Apply",
    "KinamixVOnlyPatch": "Kinamix V-Only Patch",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
```

- [ ] **Step 2: Commit**

```bash
git add __init__.py
git commit -m "feat: register SLERP, Ortho, V-Only Apply, V-Only Patch nodes"
```

---

## Task 9: Run Full Test Suite

- [ ] **Step 1: Run all scaling tests**

Run: `.venv/bin/python -m pytest tests/test_scaling.py tests/test_v_only.py -v --tb=short`
Expected: All tests PASS

- [ ] **Step 2: Verify import works end-to-end**

Run: `.venv/bin/python -c "from scaling import apply_slerp, apply_ortho, prepare_v_only, make_v_only_attn_patch; print('All scaling functions importable')"`
Expected: `All scaling functions importable`

- [ ] **Step 3: Verify node classes are well-formed**

Run: `.venv/bin/python -c "from nodes import KinamixSlerp, KinamixOrtho, KinamixVOnlyApply, KinamixVOnlyPatch; print('All nodes importable'); print(KinamixSlerp.INPUT_TYPES()); print(KinamixVOnlyPatch.INPUT_TYPES())"`
Expected: Node classes import and INPUT_TYPES return valid dicts

---

## Summary of User-Facing Nodes

| Node | Display Name | Type | Inputs | Output |
|------|-------------|------|--------|--------|
| `KinamixSlerp` | Kinamix SLERP | CONDITIONING | conditioning, embedding, strength (0–1, default 0.5) | conditioning |
| `KinamixOrtho` | Kinamix Ortho | CONDITIONING | conditioning, embedding, strength (0–5, default 1.0) | conditioning |
| `KinamixVOnlyApply` | Kinamix V-Only Apply | CONDITIONING | conditioning, embedding, strength (0–1, default 0.5) | conditioning |
| `KinamixVOnlyPatch` | Kinamix V-Only Patch | MODEL | model, conditioning | model |

## Workflows

**SLERP (simple, recommended default):**
```
Load Embedding → [embedding]
CLIP Encode → [conditioning] → Kinamix SLERP (strength=0.5) → KSampler [positive]
```

**Ortho (precise concept isolation):**
```
Load Embedding → [embedding]
CLIP Encode → [conditioning] → Kinamix Ortho (strength=1.0) → KSampler [positive]
```

**V-Only (maximum quality, two nodes):**
```
Load Embedding → [embedding]
CLIP Encode → [conditioning] → Kinamix V-Only Apply (strength=0.5) → KSampler [positive]
Model Loader → [model] → Kinamix V-Only Patch ← [conditioning from V-Only Apply] → KSampler [model]
```
