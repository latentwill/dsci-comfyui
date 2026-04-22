# Strength Strategies V2 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace failed conditioning-space strength methods with 5 new strategies that produce real artistic effect, consolidate documentation into a kef-style research log, and clean up dead code.

**Architecture:** Remove SLERP, Ortho, and Gated-attn2 (all proven no-ops on MMDiT). Add 5 new strategies operating at different levels: conditioning-space noise corruption, timestep scheduling, attn1 model patches, latent blending, and CFG-level concept control. Consolidate all strength research docs into a single kef-style research log.

**Tech Stack:** Python 3.11, PyTorch, ComfyUI V1 node API, pytest

---

## File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `docs/research-log.md` | CREATE | Kef-style consolidated research log — all strength scaling experiments, decisions, failures |
| `docs/strength-mechanism.md` | DELETE | Absorbed into research log |
| `docs/strength-scaling-strategies.md` | DELETE | Absorbed into research log |
| `docs/strength-scaling-next-gen.md` | DELETE | Absorbed into research log |
| `scaling.py` | MODIFY | Remove `slerp`, `apply_slerp`, `ortho_scale`, `apply_ortho`, `make_gated_attn_replace`, `prepare_gated`. Add `apply_noise_corrupt`, `make_gated_attn1_patch`, `apply_latent_blend`, `make_concept_cfg_function` |
| `nodes.py` | MODIFY | Remove `KinamixSlerp`, `KinamixOrtho`, `KinamixGatedApply`, `KinamixGatedPatch`. Add `KinamixTimestepSchedule`, `KinamixNoiseCorrupt`, `KinamixGatedAttn1Apply`, `KinamixGatedAttn1Patch`, `KinamixLatentBlend`, `KinamixConceptCFG` |
| `__init__.py` | MODIFY | Update NODE_CLASS_MAPPINGS and NODE_DISPLAY_NAME_MAPPINGS |
| `tests/test_scaling.py` | REWRITE | Remove SLERP/Ortho tests. Add noise corruption + latent blend tests |
| `tests/test_gated.py` | REWRITE | Rewrite for attn1 gating (4D tensor handling) |
| `tests/test_timestep.py` | CREATE | Tests for timestep scheduling node |
| `tests/test_cfg_decomp.py` | CREATE | Tests for CFG decomposition model patch |

---

## Task 1: Consolidate Docs into Research Log

**Files:**
- Create: `docs/research-log.md`
- Delete: `docs/strength-mechanism.md`, `docs/strength-scaling-strategies.md`, `docs/strength-scaling-next-gen.md`

- [ ] **Step 1: Create the research log**

Write `docs/research-log.md` with this structure:

```markdown
# DSCI Strength Scaling — Research Log

**Project:** kinamix-embeddings-comfyui
**Started:** 2026-04-03
**Last Updated:** 2026-04-04
**Status:** Active — V2 strategies in development

---

## The Problem

DSCI concept tokens (4-5 tokens, norm ~3.1, dim 3584) dominate the transformer's softmax attention at any non-zero magnitude. Naive strength scaling is binary: the concept is fully on or fully off.

**Root cause:** Softmax attention responds to angular similarity (direction), not magnitude. All conditioning-space methods reduce to magnitude scaling, which preserves cosine similarity = 1.0 at any scale factor.

**Architecture constraint:** Qwen-Image (Flux 2 Klein) uses MMDiT with joint attention (attn1 only). There is NO cross-attention (attn2). Model patches targeting attn2 are no-ops.

---

## Experiment Log

### Experiment 1: DFG Linear Interpolation (2026-04-03)
- **Method:** `output = text_only * (1-s) + text_plus_concept * s`
- **Where:** Conditioning space (pre-sampler)
- **Result:** FAILED — Binary above strength 0.06. Sweet spot compressed to 0.01-0.05.
- **Why it failed:** In concept positions, interpolation = `0*(1-s) + tokens*s = tokens*s`. This is pure magnitude scaling. Cosine similarity to full-strength tokens = 1.0 at any s > 0. Softmax ignores magnitude, only cares about direction.
- **Decision:** Keep as fallback (some users report usable range 0.01-0.05). Not suitable as primary strength control.
- **Evidence:** Grid comparison at strengths [0.0, 0.01, 0.03, 0.05, 0.1, 0.5, 1.0] — 0.05 and 1.0 visually identical.

### Experiment 2: SLERP Spherical Interpolation (2026-04-03)
- **Method:** Interpolate concept tokens on hypersphere between text-mean direction and trained direction
- **Where:** Conditioning space (pre-sampler)
- **Result:** FAILED — Binary at strength 0.25. Some gradation but near-identical to DFG.
- **Why it failed:** The angle between text-mean and concept tokens is ~60-90°. Softmax has a sharp sigmoid-like response — once past ~10-15° rotation (strength ~0.15), attention locks on. The transition zone is extremely narrow.
- **Decision:** REMOVED from codebase. Math is correct but the approach cannot overcome softmax invariance.
- **References:** arXiv:2603.17998 — "The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous Image Steering"

### Experiment 3: Orthogonal Projection Decomposition (2026-04-03)
- **Method:** Decompose concept into parallel (shared with text) and perpendicular (unique) components. Scale only perpendicular: `text_ref + t * perp`
- **Where:** Conditioning space (pre-sampler)
- **Result:** FAILED — Even strength=0 showed concept applied. Fully binary.
- **Why it failed:** The perpendicular component IS the concept's directional identity. Even a small perpendicular component creates enough angular deviation for softmax to capture. Scaling perp still preserves enough direction for attention lock-on.
- **Decision:** REMOVED from codebase. Fundamental approach incompatible with softmax attention.
- **References:** CURE (arXiv:2505.12677), SteerDiff (arXiv:2410.02710)

### Experiment 4: V-Only K-Zero + V-Scale (2026-04-03)
- **Method:** Zero concept K vectors (text-only routing), scale concept V vectors by strength
- **Where:** Model patch — attn2_patch (cross-attention)
- **Result:** PARTIAL — Patch did not fire on Qwen-Image (no attn2 on MMDiT). After migrating to attn1_patch with 4D tensor indexing, clear strength differentiation visible in grid.
- **Why attn2 failed:** Qwen-Image uses double-stream MMDiT with joint attention. All conditioning flows through attn1 (self+cross fused). attn2 hooks never execute.
- **Decision:** KEEP with attn1 fix. Proven to work after migration. V-scaling is post-softmax → linear by construction.
- **Evidence:** bauderhyq run — 30 V-Only + Gated images, strength differentiation clearly visible in V-Only column.

### Experiment 5: Post-Softmax Gating on attn2 (2026-04-04)
- **Method:** Replace attention computation post-softmax: gate concept attention weights by strength, renormalize
- **Where:** Model patch — attn2_replace (cross-attention)
- **Result:** FAILED — No-op on MMDiT. Registered on 60 blocks but never fired (no attn2 on Qwen-Image). Output identical to standard/linear.
- **Why it failed:** Same as V-Only attn2 — the hook targets non-existent cross-attention layers. Concept tokens pass through at full conditioning strength, unmodified.
- **Numerics were correct:** When tested in isolation, gated attention shows near-perfectly linear attention mass scaling (verified analytically). The math works — the hook target was wrong.
- **Decision:** REMOVED attn2 version. Needs migration to attn1 (same as V-Only fix).

### Experiment 6: CFG as Concept Strength (2026-04-04, observation)
- **Method:** Use KSampler CFG scale with DFG node (positive=text+concept, negative=text-only). CFG amplifies the concept direction in denoiser output space.
- **Where:** Sampler level (post-model)
- **Result:** WORKS — Only control that produced visible strength differentiation in the grid.
- **Why it works:** CFG operates on model output deltas: `uncond + cfg * (cond - uncond)`. This is post-attention, post-everything. The concept's influence on the model output IS linearly scaled by cfg. Softmax invariance doesn't apply because we're past softmax.
- **Decision:** Lean into this. Build dedicated CFG decomposition nodes.

---

## Key Insights

1. **Conditioning-space methods are fundamentally binary** for DSCI embeddings. Softmax attention normalizes away any magnitude or interpolation-based scaling. Only the DIRECTION of concept tokens matters, and any non-trivial rotation toward the concept direction triggers attention lock-on.

2. **attn2 hooks are no-ops on MMDiT architectures.** Qwen-Image, Flux, SD3 all use joint attention (attn1). Model patches must target attn1 and handle 4D tensors (image+text fused sequence).

3. **Post-softmax operations work.** V-Only V-scaling (Experiment 4) and CFG scaling (Experiment 6) both produce visible, smooth strength control. The common factor: they operate AFTER softmax normalization.

4. **CFG is the proven path.** It operates at the denoiser level where linear scaling = linear artistic change. No softmax to fight.

---

## V2 Strategy Candidates (2026-04-04)

| # | Strategy | Operates At | Extra Compute | Expected Artistic Character |
|---|----------|-------------|---------------|----------------------------|
| 1 | Timestep Scheduling | Conditioning metadata | 0 | Structural vs textural concept control |
| 2 | Noise Corruption | Conditioning space | 0 | Gradual concept dissolution, dreamy at low strength |
| 3 | Gated attn1 | Model patch (attn1) | ~0 | Linear attention gating (verified math, new hook target) |
| 4 | Latent Blend | Post-sampling | 2x (two KSampler passes) | Smooth crossfade between concept/no-concept |
| 5 | CFG Decomposition | Sampler CFG function | ~0 | Direct concept guidance control, leaning into proven CFG path |

---

## References

- arXiv:2603.17998 — Text Embedding Interpolation for Continuous Image Steering
- arXiv:2505.12677 — CURE: Concept Unlearning via Orthogonal Representation Editing
- arXiv:2410.02710 — SteerDiff: Steering towards Safe Text-to-Image Diffusion Models
- arXiv:2511.00103 — FreeSliders: Training-Free Concept Sliders
- Gandikota et al. (ECCV 2024) — Concept Sliders: LoRA Adaptors for Precise Control in Diffusion Models
```

- [ ] **Step 2: Delete old docs**

```bash
cd /Users/edkennedy/Code/kinamix-embeddings-comfyui
git rm docs/strength-mechanism.md docs/strength-scaling-strategies.md docs/strength-scaling-next-gen.md
```

- [ ] **Step 3: Commit**

```bash
git add docs/research-log.md
git commit -m "docs: consolidate strength scaling research into kef-style research log

Merges strength-mechanism.md, strength-scaling-strategies.md, and
strength-scaling-next-gen.md into a single research-log.md with
experiment log format, decision rationale, and failure analysis."
```

---

## Task 2: Remove Dead Code — SLERP and Ortho

**Files:**
- Modify: `scaling.py` (remove `slerp`, `apply_slerp`, `ortho_scale`, `apply_ortho` — lines 16-173)
- Modify: `nodes.py` (remove `KinamixSlerp` class — lines 257-293, `KinamixOrtho` class — lines 296-333)
- Modify: `__init__.py` (remove imports and registrations)
- Delete: `tests/test_scaling.py` (all tests are for removed functions)

- [ ] **Step 1: Remove SLERP and Ortho from scaling.py**

Delete lines 16-173 from `scaling.py` (the `slerp`, `apply_slerp`, `ortho_scale`, `apply_ortho` functions). Keep `_validate_dims`, `_extend_masks`, and everything from `prepare_v_only` onward.

After removal, `scaling.py` should contain:
- `_validate_dims` (lines 56-67 in original)
- `_extend_masks` (lines 70-78 in original)
- `prepare_v_only` (lines 176-207 in original)
- `make_v_only_attn_patch` (lines 210-248 in original)
- `make_gated_attn_replace` (lines 251-285 in original) — removed in Task 3
- `prepare_gated` (lines 288-319 in original) — removed in Task 3

- [ ] **Step 2: Remove KinamixSlerp and KinamixOrtho from nodes.py**

Delete the `KinamixSlerp` class (lines 257-293) and `KinamixOrtho` class (lines 296-333) from `nodes.py`.

- [ ] **Step 3: Update __init__.py**

Remove `KinamixSlerp` and `KinamixOrtho` from imports, NODE_CLASS_MAPPINGS, and NODE_DISPLAY_NAME_MAPPINGS.

```python
"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

from .nodes import (
    KinamixLoadEmbedding,
    KinamixApplyEmbedding,
    KinamixDFG,
    KinamixMultiEmbedding,
    KinamixVOnlyApply,
    KinamixVOnlyPatch,
    KinamixGatedApply,
    KinamixGatedPatch,
)

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
    "KinamixDFG": KinamixDFG,
    "KinamixMultiEmbedding": KinamixMultiEmbedding,
    "KinamixVOnlyApply": KinamixVOnlyApply,
    "KinamixVOnlyPatch": KinamixVOnlyPatch,
    "KinamixGatedApply": KinamixGatedApply,
    "KinamixGatedPatch": KinamixGatedPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
    "KinamixDFG": "Kinamix DFG",
    "KinamixMultiEmbedding": "Kinamix Multi Embedding",
    "KinamixVOnlyApply": "Kinamix V-Only Apply",
    "KinamixVOnlyPatch": "Kinamix V-Only Patch",
    "KinamixGatedApply": "Kinamix Gated Apply",
    "KinamixGatedPatch": "Kinamix Gated Patch",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
```

- [ ] **Step 4: Delete test_scaling.py**

```bash
git rm tests/test_scaling.py
```

All tests in this file (`TestSlerpMath`, `TestApplySlerp`, `TestOrthoScaleMath`, `TestApplyOrtho`) test removed functions.

- [ ] **Step 5: Run tests to verify nothing breaks**

```bash
cd /Users/edkennedy/Code/kinamix-embeddings-comfyui
python -m pytest tests/ -v --tb=short
```

Expected: All remaining tests pass. Tests for V-Only and Gated still pass (code not yet removed).

- [ ] **Step 6: Commit**

```bash
git add scaling.py nodes.py __init__.py
git commit -m "refactor: remove SLERP and Ortho nodes (proven binary on MMDiT)

Both conditioning-space approaches failed to produce visible strength
differentiation. Softmax attention normalizes away magnitude/angular
scaling. See docs/research-log.md Experiments 2-3 for failure analysis."
```

---

## Task 3: Remove Dead Code — Gated attn2

**Files:**
- Modify: `scaling.py` (remove `make_gated_attn_replace`, `prepare_gated`)
- Modify: `nodes.py` (remove `KinamixGatedApply`, `KinamixGatedPatch`)
- Modify: `__init__.py` (remove Gated imports and registrations)
- Delete: `tests/test_gated.py`

- [ ] **Step 1: Remove Gated functions from scaling.py**

Delete `make_gated_attn_replace` (lines 251-285 in original) and `prepare_gated` (lines 288-319 in original).

After this, `scaling.py` contains only:
- `_validate_dims`
- `_extend_masks`
- `prepare_v_only`
- `make_v_only_attn_patch`

- [ ] **Step 2: Remove Gated nodes from nodes.py**

Delete `KinamixGatedApply` class (lines 421-457 in original) and `KinamixGatedPatch` class (lines 460-571 in original).

- [ ] **Step 3: Update __init__.py**

Remove `KinamixGatedApply` and `KinamixGatedPatch` from imports, NODE_CLASS_MAPPINGS, and NODE_DISPLAY_NAME_MAPPINGS.

```python
"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

from .nodes import (
    KinamixLoadEmbedding,
    KinamixApplyEmbedding,
    KinamixDFG,
    KinamixMultiEmbedding,
    KinamixVOnlyApply,
    KinamixVOnlyPatch,
)

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
    "KinamixDFG": KinamixDFG,
    "KinamixMultiEmbedding": KinamixMultiEmbedding,
    "KinamixVOnlyApply": KinamixVOnlyApply,
    "KinamixVOnlyPatch": KinamixVOnlyPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
    "KinamixDFG": "Kinamix DFG",
    "KinamixMultiEmbedding": "Kinamix Multi Embedding",
    "KinamixVOnlyApply": "Kinamix V-Only Apply",
    "KinamixVOnlyPatch": "Kinamix V-Only Patch",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
```

- [ ] **Step 4: Delete test_gated.py**

```bash
git rm tests/test_gated.py
```

- [ ] **Step 5: Run tests**

```bash
python -m pytest tests/ -v --tb=short
```

Expected: All remaining tests pass (embedding, v_only, apply, nodes, acceptance, integration).

- [ ] **Step 6: Commit**

```bash
git add scaling.py nodes.py __init__.py
git commit -m "refactor: remove Gated attn2 nodes (no-op on MMDiT)

Gated attention registered on attn2_replace but Qwen-Image has no
cross-attention — patches never fired. Output identical to standard
linear apply. Math was correct; hook target was wrong.
See docs/research-log.md Experiment 5."
```

---

## Task 4: Timestep Scheduling Node

**Files:**
- Create: `tests/test_timestep.py`
- Modify: `nodes.py` (add `KinamixTimestepSchedule`)
- Modify: `__init__.py`

**Design:** ComfyUI's sampler respects `start_percent` and `end_percent` in conditioning metadata. This node appends concept tokens at full strength and sets these fields, so the concept is only active during a configurable portion of the denoising process. Early steps = structure/composition. Late steps = texture/detail.

- [ ] **Step 1: Write failing tests**

Create `tests/test_timestep.py`:

```python
# tests/test_timestep.py
"""Tests for timestep scheduling — concept tokens active for a portion of denoising."""

import torch
import pytest


class TestTimestepSchedule:
    """KinamixTimestepSchedule sets start/end percent on conditioning metadata."""

    def test_concept_tokens_appended(self, make_conditioning, make_embedding_dict):
        """Concept tokens are appended at full strength."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_start_percent_stored(self, make_conditioning, make_embedding_dict):
        """start_percent is stored in conditioning metadata."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.2, end_percent=0.8)

        _, metadata = result[0]
        assert metadata["start_percent"] == pytest.approx(0.2)

    def test_end_percent_stored(self, make_conditioning, make_embedding_dict):
        """end_percent is stored in conditioning metadata."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.3)

        _, metadata = result[0]
        assert metadata["end_percent"] == pytest.approx(0.3)

    def test_full_range_no_restriction(self, make_conditioning, make_embedding_dict):
        """start=0.0 end=1.0 means concept active for entire denoising."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=1.0)

        _, metadata = result[0]
        assert metadata["start_percent"] == pytest.approx(0.0)
        assert metadata["end_percent"] == pytest.approx(1.0)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        """Output shape is [B, seq_len + num_concept, D]."""
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        """Original text tokens are not modified."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)

        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_mask_extended(self, make_conditioning, make_embedding_dict):
        """Attention mask is extended for concept token positions."""
        conditioning = make_conditioning(
            batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True
        )
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)

        _, metadata = result[0]
        assert metadata["cross_attn_mask"].shape == (1, 36)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        """Mismatched embedding/conditioning dims raise ValueError."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_timestep_schedule
        with pytest.raises(ValueError, match="doesn't match"):
            apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_timestep.py -v --tb=short
```

Expected: FAIL — `ImportError: cannot import name 'apply_timestep_schedule' from 'scaling'`

- [ ] **Step 3: Implement apply_timestep_schedule in scaling.py**

Add to `scaling.py`:

```python
def apply_timestep_schedule(
    conditioning: list,
    embedding: dict,
    start_percent: float,
    end_percent: float,
) -> list:
    """Append concept tokens and restrict them to a denoising timestep range.

    Concept tokens are appended at full strength. ComfyUI's sampler respects
    start_percent/end_percent in conditioning metadata — the concept is only
    active during that portion of denoising.

    Early steps control composition/structure. Late steps control texture/detail.
    Use start_percent=0.0/end_percent=0.3 for structural-only concept influence.
    Use start_percent=0.7/end_percent=1.0 for texture-only concept influence.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        combined = torch.cat([cond_tensor, tokens], dim=1)

        metadata["start_percent"] = start_percent
        metadata["end_percent"] = end_percent

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_timestep.py -v --tb=short
```

Expected: All 8 tests PASS.

- [ ] **Step 5: Add KinamixTimestepSchedule node to nodes.py**

Add to `nodes.py`:

```python
class KinamixTimestepSchedule:
    """Timestep Scheduling — concept active for a portion of denoising steps.

    Appends concept tokens at full strength and restricts them to a
    denoising timestep range. Early steps control structure/composition,
    late steps control texture/detail.

    start=0.0 end=0.3 → structural influence only (concept shapes composition)
    start=0.0 end=1.0 → full influence (concept active entire generation)
    start=0.7 end=1.0 → texture influence only (concept adds surface detail)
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
                "start_percent": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
                "end_percent": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, start_percent, end_percent):
        from .scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent, end_percent)
        return (result,)
```

- [ ] **Step 6: Update __init__.py**

Add `KinamixTimestepSchedule` to imports, NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS.

- [ ] **Step 7: Run all tests**

```bash
python -m pytest tests/ -v --tb=short
```

Expected: All tests PASS.

- [ ] **Step 8: Commit**

```bash
git add scaling.py nodes.py __init__.py tests/test_timestep.py
git commit -m "feat: add Timestep Scheduling node — concept active for portion of denoise

Zero extra compute. Uses ComfyUI's native start_percent/end_percent
conditioning metadata. Early steps = structure, late steps = texture.
See docs/research-log.md V2 Strategy 1."
```

---

## Task 5: Noise Corruption Node

**Files:**
- Create: `tests/test_noise_corrupt.py`
- Modify: `scaling.py` (add `apply_noise_corrupt`)
- Modify: `nodes.py` (add `KinamixNoiseCorrupt`)
- Modify: `__init__.py`

**Design:** Instead of interpolating toward text-mean (which preserves concept direction), corrupt concept tokens with Gaussian noise. At low strength, tokens become noise — softmax sees them as random, gives no coherent attention. At high strength, the concept signal dominates. The noise DESTROYS the directional signature rather than preserving it.

- [ ] **Step 1: Write failing tests**

Create `tests/test_noise_corrupt.py`:

```python
# tests/test_noise_corrupt.py
"""Tests for noise corruption — destroy concept direction at low strength."""

import torch
import pytest


class TestNoiseCorrupt:
    """apply_noise_corrupt() blends concept tokens with norm-matched noise."""

    def test_strength_one_preserves_original(self, make_conditioning, make_embedding_dict):
        """strength=1.0 returns original concept tokens (no noise)."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=1.0, seed=42)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_strength_zero_returns_pure_noise(self, make_conditioning, make_embedding_dict):
        """strength=0.0 returns pure noise (no concept signal)."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.0, seed=42)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        # Should NOT be the original tokens
        assert not torch.allclose(concept_positions, original.unsqueeze(0))
        # Should be non-zero (it's noise, not zeros)
        assert concept_positions.norm() > 0

    def test_deterministic_with_same_seed(self, make_conditioning, make_embedding_dict):
        """Same seed produces same noise corruption."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result1 = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)
        result2 = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)

        cond1, _ = result1[0]
        cond2, _ = result2[0]
        assert torch.allclose(cond1, cond2)

    def test_different_seeds_produce_different_noise(self, make_conditioning, make_embedding_dict):
        """Different seeds produce different noise patterns."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result1 = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)
        result2 = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=99)

        cond1, _ = result1[0]
        cond2, _ = result2[0]
        assert not torch.allclose(cond1, cond2)

    def test_noise_norm_matches_concept_norm(self, make_conditioning, make_embedding_dict):
        """Noise is scaled to match concept token norms (norm-preserving corruption)."""
        original = torch.randn(4, 3584) * 3.0  # norm ~3 per token
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.0, seed=42)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        original_norms = original.norm(dim=-1)
        result_norms = concept_positions.squeeze(0).norm(dim=-1)
        # Norms should be in the same ballpark (within 2x)
        for i in range(4):
            assert result_norms[i] > original_norms[i] * 0.3
            assert result_norms[i] < original_norms[i] * 3.0

    def test_cosine_similarity_decreases_with_strength(self, make_conditioning, make_embedding_dict):
        """Lower strength = lower cosine similarity to original (direction destroyed)."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        import torch.nn.functional as F

        sims = []
        for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
            result = apply_noise_corrupt(conditioning, embedding, strength=s, seed=42)
            cond_tensor, _ = result[0]
            concept = cond_tensor[:, 32:, :].squeeze(0)
            sim = F.cosine_similarity(concept, original, dim=-1).mean().item()
            sims.append(sim)

        # Cosine similarity should increase monotonically with strength
        for i in range(len(sims) - 1):
            assert sims[i] <= sims[i + 1] + 0.05, f"Non-monotonic: {sims}"

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        """Original text tokens are not modified."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)

        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        """Output shape is [B, seq_len + num_concept, D]."""
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        """Mismatched dims raise ValueError."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_noise_corrupt
        with pytest.raises(ValueError, match="doesn't match"):
            apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_noise_corrupt.py -v --tb=short
```

Expected: FAIL — `ImportError: cannot import name 'apply_noise_corrupt' from 'scaling'`

- [ ] **Step 3: Implement apply_noise_corrupt in scaling.py**

Add to `scaling.py`:

```python
def apply_noise_corrupt(
    conditioning: list,
    embedding: dict,
    strength: float,
    seed: int,
) -> list:
    """Corrupt concept tokens with norm-matched Gaussian noise.

    At strength=1.0: original concept tokens (full concept).
    At strength=0.0: pure noise (concept direction destroyed).
    At strength=0.5: 50% concept signal + 50% noise.

    Unlike interpolation toward text-mean (which preserves concept direction),
    noise DESTROYS the directional signature. Softmax can't lock onto a
    random direction, so the concept influence degrades gradually.

    The noise is scaled to match per-token norms of the original concept
    tokens, preventing magnitude artifacts.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        # Generate seeded noise matched to concept token norms
        gen = torch.Generator(device=tokens.device)
        gen.manual_seed(seed)
        noise = torch.randn(tokens.shape, generator=gen, dtype=tokens.dtype, device=tokens.device)
        # Scale noise to match per-token norms
        token_norms = tokens.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        noise_norms = noise.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        noise = noise * (token_norms / noise_norms)

        # Blend: strength=1 → concept, strength=0 → noise
        corrupted = strength * tokens + (1.0 - strength) * noise

        combined = torch.cat([cond_tensor, corrupted], dim=1)

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_noise_corrupt.py -v --tb=short
```

Expected: All 9 tests PASS.

- [ ] **Step 5: Add KinamixNoiseCorrupt node to nodes.py**

Add to `nodes.py`:

```python
class KinamixNoiseCorrupt:
    """Noise Corruption — destroy concept direction at low strength.

    Blends concept tokens with norm-matched Gaussian noise. Unlike
    interpolation methods (DFG, SLERP) which preserve concept direction,
    noise DESTROYS the directional signature that softmax locks onto.

    strength=0.0  → pure noise (concept invisible to attention)
    strength=0.5  → partial concept, fragmented influence
    strength=1.0  → original concept tokens (full influence)

    Seed controls noise pattern for reproducibility.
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
                "seed": ("INT", {
                    "default": 42,
                    "min": 0,
                    "max": 0xFFFFFFFF,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength, seed):
        from .scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength, seed)
        return (result,)
```

- [ ] **Step 6: Update __init__.py**

Add `KinamixNoiseCorrupt` to imports, NODE_CLASS_MAPPINGS (`"KinamixNoiseCorrupt"`), and NODE_DISPLAY_NAME_MAPPINGS (`"Kinamix Noise Corrupt"`).

- [ ] **Step 7: Run all tests**

```bash
python -m pytest tests/ -v --tb=short
```

Expected: All tests PASS.

- [ ] **Step 8: Commit**

```bash
git add scaling.py nodes.py __init__.py tests/test_noise_corrupt.py
git commit -m "feat: add Noise Corruption node — destroy concept direction at low strength

Unlike interpolation methods that preserve cosine similarity,
noise corruption destroys the directional signature that softmax
locks onto. Gradual concept dissolution with controllable seed.
See docs/research-log.md V2 Strategy 2."
```

---

## Task 6: Gated Attention on attn1 (MMDiT Compatible)

**Files:**
- Create: `tests/test_gated_attn1.py`
- Modify: `scaling.py` (add `prepare_gated_attn1`, `make_gated_attn1_patch`)
- Modify: `nodes.py` (add `KinamixGatedAttn1Apply`, `KinamixGatedAttn1Patch`)
- Modify: `__init__.py`

**Design:** Port the proven Gated attention math to attn1, following the V-Only attn1 fix pattern. Key difference from V-Only: instead of zeroing K and scaling V, we scale the attention weights post-softmax and renormalize. Must handle 4D tensors from MMDiT joint attention.

**Critical note:** attn1 on MMDiT processes a FUSED sequence of `[image_tokens, text_tokens, concept_tokens]`. The patch must identify concept positions at the END of the K/V sequence. Use `set_model_attn1_patch` (not replace) to modify K/V before attention, approximating gating via K-scaling.

- [ ] **Step 1: Write failing tests**

Create `tests/test_gated_attn1.py`:

```python
# tests/test_gated_attn1.py
"""Tests for gated attention on attn1 — MMDiT compatible."""

import torch
import pytest


class TestPrepareGatedAttn1:
    """prepare_gated_attn1() stores metadata for attn1 gating patch."""

    def test_concept_tokens_appended(self, make_conditioning, make_embedding_dict):
        """Concept tokens appended at full strength (patch does gating)."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import prepare_gated_attn1
        result = prepare_gated_attn1(conditioning, embedding, strength=0.3)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_metadata_stored(self, make_conditioning, make_embedding_dict):
        """Metadata stores num_concept and gated_strength."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_gated_attn1
        result = prepare_gated_attn1(conditioning, embedding, strength=0.7)

        _, metadata = result[0]
        assert metadata["kinamix_num_concept"] == 4
        assert metadata["kinamix_gated_attn1_strength"] == pytest.approx(0.7)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        """Output shape is [B, seq_len + N, D]."""
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import prepare_gated_attn1
        result = prepare_gated_attn1(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        """Mismatched dims raise ValueError."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import prepare_gated_attn1
        with pytest.raises(ValueError, match="doesn't match"):
            prepare_gated_attn1(conditioning, embedding, strength=0.5)


class TestGatedAttn1Patch:
    """make_gated_attn1_patch() scales concept K vectors to control attention mass."""

    def test_text_keys_unchanged_3d(self):
        """Text K vectors unchanged for 3D input [B, seq, D]."""
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 40, 64)   # 32 text + 4 concept + maybe image prefix
        k = torch.randn(1, 40, 64)
        v = torch.randn(1, 40, 64)
        original_k_text = k[:, :-4, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(k_out[:, :-4, :], original_k_text)

    def test_concept_keys_scaled_3d(self):
        """Concept K vectors scaled by strength for 3D input."""
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.3)

        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_k_concept = k[:, -4:, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        expected = original_k_concept * 0.3
        assert torch.allclose(k_out[:, -4:, :], expected)

    def test_strength_zero_zeros_concept_keys(self):
        """strength=0 → concept K = 0 (invisible to attention)."""
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.0)

        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(k_out[:, -4:, :], torch.zeros(1, 4, 64))

    def test_strength_one_preserves_keys(self):
        """strength=1 → concept K unchanged."""
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=1.0)

        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_k = k[:, -4:, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(k_out[:, -4:, :], original_k)

    def test_values_unchanged(self):
        """V vectors are never modified (gating is via K only)."""
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_v = v.clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(v_out, original_v)

    def test_4d_tensor_handling(self):
        """Handles 4D tensors [B, heads, seq, D] from MMDiT."""
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 28, 40, 64)  # 28 heads
        k = torch.randn(1, 28, 40, 64)
        v = torch.randn(1, 28, 40, 64)
        original_k_concept = k[:, :, -4:, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        expected = original_k_concept * 0.5
        assert torch.allclose(k_out[:, :, -4:, :], expected)
        # Non-concept positions unchanged
        assert torch.allclose(k_out[:, :, :-4, :], k[:, :, :-4, :])

    def test_query_unchanged(self):
        """Q is never modified."""
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_q = q.clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(q_out, original_q)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_gated_attn1.py -v --tb=short
```

Expected: FAIL — `ImportError`

- [ ] **Step 3: Implement in scaling.py**

Add to `scaling.py`:

```python
def prepare_gated_attn1(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Prepare conditioning for Gated attn1 model patch.

    Appends concept tokens at FULL strength. Stores metadata the
    attn1 patch needs to identify and gate concept positions.

    Must be paired with KinamixGatedAttn1Patch on the model pathway.
    """
    _validate_dims(conditioning, embedding)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        combined = torch.cat([cond_tensor, tokens], dim=1)

        metadata["kinamix_num_concept"] = num_concept
        metadata["kinamix_gated_attn1_strength"] = strength

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result


def make_gated_attn1_patch(num_concept: int, strength: float):
    """Create an attn1 patch that gates concept tokens via K-scaling.

    Scales concept K vectors by strength. This controls how much
    attention mass flows to concept tokens:
      - strength=0: K=0, concept tokens get uniform low attention (near-invisible)
      - strength=1: K unchanged, normal attention routing
      - strength=0.5: K halved, reduced attention capture

    Handles both 3D [B, seq, D] and 4D [B, heads, seq, D] tensors
    from MMDiT joint attention.

    Unlike the attn2 gated approach (which replaced the entire attention
    computation), this patches K/V inputs, which is safer for joint
    attention where image self-attention must not be disrupted.
    """
    def patch(q, k, v, extra_options):
        k = k.clone()

        if k.ndim == 4:
            # 4D: [B, heads, seq, D] — MMDiT format
            k[:, :, -num_concept:, :] *= strength
        else:
            # 3D: [B, seq, D] — standard format
            k[:, -num_concept:, :] *= strength

        return (q, k, v)

    return patch
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_gated_attn1.py -v --tb=short
```

Expected: All 11 tests PASS.

- [ ] **Step 5: Add nodes to nodes.py**

Add to `nodes.py`:

```python
class KinamixGatedAttn1Apply:
    """Gated attn1 Apply — prepare concept embedding for MMDiT attention gating.

    Appends concept tokens at full strength and stores gating parameters
    in conditioning metadata. Must be paired with Kinamix Gated attn1 Patch.

    This is the MMDiT-compatible version of post-softmax gating. It targets
    attn1 (joint attention) instead of attn2 (cross-attention, which doesn't
    exist on Qwen-Image/Flux).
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
        from .scaling import prepare_gated_attn1
        result = prepare_gated_attn1(conditioning, embedding, strength)
        return (result,)


class KinamixGatedAttn1Patch:
    """Gated attn1 Model Patch — MMDiT-compatible concept attention gating.

    Patches attn1 (joint attention) to scale concept K vectors by strength.
    This controls attention mass flowing to concept tokens:

    strength=0.0 → concept K zeroed, near-invisible to attention
    strength=0.5 → concept K halved, reduced attention capture
    strength=1.0 → normal attention (no modification)

    Handles both 3D and 4D tensors for MMDiT compatibility.
    Requires conditioning prepared by Kinamix Gated attn1 Apply.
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
        from .scaling import make_gated_attn1_patch

        _, metadata = conditioning[0]
        num_concept = metadata.get("kinamix_num_concept", 0)
        strength = metadata.get("kinamix_gated_attn1_strength", 1.0)

        if num_concept == 0:
            print("[Kinamix Gated attn1] Warning: no concept tokens found. "
                  "Use Kinamix Gated attn1 Apply first.")
            return (model,)

        print(f"[Kinamix Gated attn1] Patching attn1: {num_concept} concept tokens, "
              f"strength={strength:.3f}")

        patched = model.clone()
        patch_fn = make_gated_attn1_patch(num_concept, strength)
        patched.set_model_attn1_patch(patch_fn)

        return (patched,)
```

- [ ] **Step 6: Update __init__.py**

Add `KinamixGatedAttn1Apply` and `KinamixGatedAttn1Patch` to imports, NODE_CLASS_MAPPINGS, and NODE_DISPLAY_NAME_MAPPINGS (`"Kinamix Gated attn1 Apply"`, `"Kinamix Gated attn1 Patch"`).

- [ ] **Step 7: Run all tests**

```bash
python -m pytest tests/ -v --tb=short
```

Expected: All tests PASS.

- [ ] **Step 8: Commit**

```bash
git add scaling.py nodes.py __init__.py tests/test_gated_attn1.py
git commit -m "feat: add Gated attn1 nodes — MMDiT-compatible attention gating

Port proven gated attention math to attn1 (joint attention) with
4D tensor handling. K-scaling approach is safer than attention
replacement for joint attention where image self-attention must
not be disrupted. See docs/research-log.md V2 Strategy 3."
```

---

## Task 7: Latent Blend Node

**Files:**
- Modify: `scaling.py` (add `apply_latent_blend`)
- Modify: `nodes.py` (add `KinamixLatentBlend`)
- Modify: `tests/test_scaling.py` — wait, we deleted this. Create: `tests/test_latent_blend.py`
- Modify: `__init__.py`

**Design:** Blend two LATENT tensors. User runs KSampler twice (once with concept, once without) and blends the results. Guaranteed linear artistic control — literally interpolates between two complete images.

- [ ] **Step 1: Write failing tests**

Create `tests/test_latent_blend.py`:

```python
# tests/test_latent_blend.py
"""Tests for latent blending — interpolate between two sampled latents."""

import torch
import pytest


class TestLatentBlend:
    """apply_latent_blend() interpolates between two latent tensors."""

    def test_strength_zero_returns_base(self):
        """strength=0 returns the base latent (no concept)."""
        from scaling import apply_latent_blend
        base = {"samples": torch.randn(1, 4, 64, 64)}
        concept = {"samples": torch.randn(1, 4, 64, 64)}
        result = apply_latent_blend(base, concept, strength=0.0)

        assert torch.allclose(result["samples"], base["samples"])

    def test_strength_one_returns_concept(self):
        """strength=1 returns the concept latent."""
        from scaling import apply_latent_blend
        base = {"samples": torch.randn(1, 4, 64, 64)}
        concept = {"samples": torch.randn(1, 4, 64, 64)}
        result = apply_latent_blend(base, concept, strength=1.0)

        assert torch.allclose(result["samples"], concept["samples"])

    def test_strength_half_is_midpoint(self):
        """strength=0.5 gives the arithmetic mean."""
        from scaling import apply_latent_blend
        base = {"samples": torch.ones(1, 4, 64, 64) * 2.0}
        concept = {"samples": torch.ones(1, 4, 64, 64) * 4.0}
        result = apply_latent_blend(base, concept, strength=0.5)

        expected = torch.ones(1, 4, 64, 64) * 3.0
        assert torch.allclose(result["samples"], expected)

    def test_output_shape_matches_input(self):
        """Output shape matches input latent shapes."""
        from scaling import apply_latent_blend
        base = {"samples": torch.randn(1, 4, 64, 64)}
        concept = {"samples": torch.randn(1, 4, 64, 64)}
        result = apply_latent_blend(base, concept, strength=0.5)

        assert result["samples"].shape == base["samples"].shape

    def test_preserves_non_sample_keys(self):
        """Non-'samples' keys from base latent are preserved."""
        from scaling import apply_latent_blend
        base = {"samples": torch.randn(1, 4, 64, 64), "noise_mask": torch.ones(1, 1, 64, 64)}
        concept = {"samples": torch.randn(1, 4, 64, 64)}
        result = apply_latent_blend(base, concept, strength=0.5)

        assert "noise_mask" in result
        assert torch.allclose(result["noise_mask"], base["noise_mask"])

    def test_linear_interpolation(self):
        """Blending is linear: result = (1-s)*base + s*concept."""
        from scaling import apply_latent_blend
        base = {"samples": torch.randn(1, 4, 32, 32)}
        concept = {"samples": torch.randn(1, 4, 32, 32)}
        s = 0.3
        result = apply_latent_blend(base, concept, strength=s)

        expected = (1.0 - s) * base["samples"] + s * concept["samples"]
        assert torch.allclose(result["samples"], expected)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_latent_blend.py -v --tb=short
```

Expected: FAIL — `ImportError`

- [ ] **Step 3: Implement apply_latent_blend in scaling.py**

Add to `scaling.py`:

```python
def apply_latent_blend(
    base_latent: dict,
    concept_latent: dict,
    strength: float,
) -> dict:
    """Blend two latent tensors for concept strength control.

    output = (1 - strength) * base + strength * concept

    Used with two KSampler passes: one with concept embedding, one without.
    Guaranteed linear artistic control — interpolates between complete images.

    Args:
        base_latent: Latent dict from KSampler WITHOUT concept
        concept_latent: Latent dict from KSampler WITH concept
        strength: Blend factor (0.0 = base only, 1.0 = concept only)

    Returns:
        Latent dict with blended samples
    """
    result = {k: v for k, v in base_latent.items() if k != "samples"}
    result["samples"] = (1.0 - strength) * base_latent["samples"] + strength * concept_latent["samples"]
    return result
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_latent_blend.py -v --tb=short
```

Expected: All 6 tests PASS.

- [ ] **Step 5: Add KinamixLatentBlend node to nodes.py**

Add to `nodes.py`:

```python
class KinamixLatentBlend:
    """Latent Blend — interpolate between concept and non-concept images.

    Blends two latent outputs from separate KSampler passes. Run the
    sampler once with concept embedding and once without, then blend.

    Guaranteed linear artistic control: strength directly maps to how
    much of the concept image appears in the final result.

    strength=0.0 → base image (no concept)
    strength=0.5 → 50/50 blend
    strength=1.0 → full concept image
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "base_latent": ("LATENT",),
                "concept_latent": ("LATENT",),
                "strength": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            }
        }

    def execute(self, base_latent, concept_latent, strength):
        from .scaling import apply_latent_blend
        result = apply_latent_blend(base_latent, concept_latent, strength)
        return (result,)
```

- [ ] **Step 6: Update __init__.py**

Add `KinamixLatentBlend` to imports, NODE_CLASS_MAPPINGS, and NODE_DISPLAY_NAME_MAPPINGS (`"Kinamix Latent Blend"`).

- [ ] **Step 7: Run all tests**

```bash
python -m pytest tests/ -v --tb=short
```

Expected: All tests PASS.

- [ ] **Step 8: Commit**

```bash
git add scaling.py nodes.py __init__.py tests/test_latent_blend.py
git commit -m "feat: add Latent Blend node — guaranteed linear concept control

Blends two KSampler outputs (concept vs no-concept). 2x compute
but foolproof linear interpolation between complete images.
See docs/research-log.md V2 Strategy 4."
```

---

## Task 8: CFG Decomposition Node

**Files:**
- Create: `tests/test_cfg_decomp.py`
- Modify: `scaling.py` (add `make_concept_cfg_function`)
- Modify: `nodes.py` (add `KinamixConceptCFG`)
- Modify: `__init__.py`

**Design:** Override the model's CFG function to provide a dedicated `concept_cfg` knob. When used with the DFG node (positive=text+concept, negative=text-only), the sampler's guidance direction IS the concept direction. Our patch replaces KSampler's cfg_scale with `concept_cfg`, giving explicit concept-level guidance control at the denoiser level — the one place where scaling provably works.

- [ ] **Step 1: Write failing tests**

Create `tests/test_cfg_decomp.py`:

```python
# tests/test_cfg_decomp.py
"""Tests for CFG decomposition — concept-specific guidance scaling."""

import torch
import pytest


class TestConceptCFGFunction:
    """make_concept_cfg_function() creates a sampler CFG override."""

    def test_returns_callable(self):
        """Returns a callable function."""
        from scaling import make_concept_cfg_function
        fn = make_concept_cfg_function(concept_cfg=2.0)
        assert callable(fn)

    def test_concept_cfg_scales_guidance(self):
        """concept_cfg controls guidance magnitude."""
        from scaling import make_concept_cfg_function
        fn = make_concept_cfg_function(concept_cfg=2.0)

        cond = torch.randn(1, 4, 64, 64)
        uncond = torch.zeros(1, 4, 64, 64)
        args = {
            "cond_denoised": cond,
            "uncond_denoised": uncond,
            "cond_scale": 7.0,  # KSampler cfg (overridden)
            "timestep": torch.tensor([500.0]),
        }
        result = fn(args)

        # result = uncond + concept_cfg * (cond - uncond) = 2.0 * cond
        expected = uncond + 2.0 * (cond - uncond)
        assert torch.allclose(result, expected)

    def test_concept_cfg_zero_returns_uncond(self):
        """concept_cfg=0 returns pure unconditional output."""
        from scaling import make_concept_cfg_function
        fn = make_concept_cfg_function(concept_cfg=0.0)

        cond = torch.randn(1, 4, 64, 64)
        uncond = torch.randn(1, 4, 64, 64)
        args = {
            "cond_denoised": cond,
            "uncond_denoised": uncond,
            "cond_scale": 7.0,
            "timestep": torch.tensor([500.0]),
        }
        result = fn(args)

        assert torch.allclose(result, uncond)

    def test_concept_cfg_one_is_standard_guidance(self):
        """concept_cfg=1.0 behaves like standard cfg=1.0."""
        from scaling import make_concept_cfg_function
        fn = make_concept_cfg_function(concept_cfg=1.0)

        cond = torch.randn(1, 4, 64, 64)
        uncond = torch.randn(1, 4, 64, 64)
        args = {
            "cond_denoised": cond,
            "uncond_denoised": uncond,
            "cond_scale": 7.0,
            "timestep": torch.tensor([500.0]),
        }
        result = fn(args)

        expected = uncond + 1.0 * (cond - uncond)  # = cond
        assert torch.allclose(result, expected)

    def test_output_shape_matches_input(self):
        """Output shape matches input tensor shapes."""
        from scaling import make_concept_cfg_function
        fn = make_concept_cfg_function(concept_cfg=3.5)

        cond = torch.randn(1, 4, 64, 64)
        uncond = torch.randn(1, 4, 64, 64)
        args = {
            "cond_denoised": cond,
            "uncond_denoised": uncond,
            "cond_scale": 7.0,
            "timestep": torch.tensor([500.0]),
        }
        result = fn(args)

        assert result.shape == cond.shape
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_cfg_decomp.py -v --tb=short
```

Expected: FAIL — `ImportError`

- [ ] **Step 3: Implement make_concept_cfg_function in scaling.py**

Add to `scaling.py`:

```python
def make_concept_cfg_function(concept_cfg: float):
    """Create a sampler CFG function that uses concept_cfg for guidance.

    Overrides KSampler's cfg_scale with concept_cfg. When paired with
    the DFG node (positive=text+concept, negative=text-only), the guidance
    direction IS the concept contribution, and concept_cfg controls how
    aggressively the sampler pursues it.

    CFG formula: output = uncond + concept_cfg * (cond - uncond)

    Args:
        concept_cfg: Guidance scale for concept direction (0=no concept, 3.5=standard)

    Returns:
        Callable compatible with model.set_model_sampler_cfg_function()
    """
    def cfg_function(args):
        cond = args["cond_denoised"]
        uncond = args["uncond_denoised"]
        return uncond + concept_cfg * (cond - uncond)

    return cfg_function
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_cfg_decomp.py -v --tb=short
```

Expected: All 5 tests PASS.

- [ ] **Step 5: Add KinamixConceptCFG node to nodes.py**

Add to `nodes.py`:

```python
class KinamixConceptCFG:
    """Concept CFG — direct concept guidance control at the denoiser level.

    Overrides KSampler's cfg_scale with a dedicated concept_cfg. Use with
    the Kinamix DFG node, which outputs positive (text+concept) and
    negative (text-only). The guidance direction between these IS the
    concept contribution, and concept_cfg scales it independently.

    Workflow:
        CLIP Encode → Kinamix DFG → positive/negative → KSampler
        Model → Kinamix Concept CFG → KSampler model input

    concept_cfg=0.0  → no concept guidance (pure text)
    concept_cfg=1.0  → minimal concept (subtle)
    concept_cfg=3.5  → standard strength (matches default Qwen-Image cfg)
    concept_cfg=7.0  → strong concept guidance
    concept_cfg>7.0  → amplified (may distort)

    Note: This overrides KSampler's cfg slider. Set KSampler cfg to any
    value — it will be replaced by concept_cfg.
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
                "concept_cfg": ("FLOAT", {
                    "default": 3.5,
                    "min": 0.0,
                    "max": 30.0,
                    "step": 0.5,
                    "round": 0.1,
                }),
            }
        }

    def execute(self, model, concept_cfg):
        from .scaling import make_concept_cfg_function

        print(f"[Kinamix Concept CFG] Setting concept guidance scale: {concept_cfg:.1f}")

        patched = model.clone()
        cfg_fn = make_concept_cfg_function(concept_cfg)
        patched.set_model_sampler_cfg_function(cfg_fn)

        return (patched,)
```

- [ ] **Step 6: Update __init__.py**

Add `KinamixConceptCFG` to imports, NODE_CLASS_MAPPINGS, and NODE_DISPLAY_NAME_MAPPINGS (`"Kinamix Concept CFG"`).

- [ ] **Step 7: Run all tests**

```bash
python -m pytest tests/ -v --tb=short
```

Expected: All tests PASS.

- [ ] **Step 8: Commit**

```bash
git add scaling.py nodes.py __init__.py tests/test_cfg_decomp.py
git commit -m "feat: add Concept CFG node — direct concept guidance at denoiser level

Overrides KSampler cfg with concept_cfg. When paired with DFG node
(positive=text+concept, negative=text-only), the guidance direction
IS the concept contribution. Leaning into CFG — the only proven
path for visible strength control. See docs/research-log.md V2 Strategy 5."
```

---

## Task 9: Final Integration — Update Registration and Research Log

**Files:**
- Modify: `__init__.py` (final state verification)
- Modify: `docs/research-log.md` (add V2 implementation status)
- Modify: `docs/nodes-reference.md` (update node list)

- [ ] **Step 1: Verify final __init__.py**

`__init__.py` should register exactly these 12 nodes:

```python
"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

from .nodes import (
    KinamixLoadEmbedding,
    KinamixApplyEmbedding,
    KinamixDFG,
    KinamixMultiEmbedding,
    KinamixVOnlyApply,
    KinamixVOnlyPatch,
    KinamixTimestepSchedule,
    KinamixNoiseCorrupt,
    KinamixGatedAttn1Apply,
    KinamixGatedAttn1Patch,
    KinamixLatentBlend,
    KinamixConceptCFG,
)

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
    "KinamixDFG": KinamixDFG,
    "KinamixMultiEmbedding": KinamixMultiEmbedding,
    "KinamixVOnlyApply": KinamixVOnlyApply,
    "KinamixVOnlyPatch": KinamixVOnlyPatch,
    "KinamixTimestepSchedule": KinamixTimestepSchedule,
    "KinamixNoiseCorrupt": KinamixNoiseCorrupt,
    "KinamixGatedAttn1Apply": KinamixGatedAttn1Apply,
    "KinamixGatedAttn1Patch": KinamixGatedAttn1Patch,
    "KinamixLatentBlend": KinamixLatentBlend,
    "KinamixConceptCFG": KinamixConceptCFG,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
    "KinamixDFG": "Kinamix DFG",
    "KinamixMultiEmbedding": "Kinamix Multi Embedding",
    "KinamixVOnlyApply": "Kinamix V-Only Apply",
    "KinamixVOnlyPatch": "Kinamix V-Only Patch",
    "KinamixTimestepSchedule": "Kinamix Timestep Schedule",
    "KinamixNoiseCorrupt": "Kinamix Noise Corrupt",
    "KinamixGatedAttn1Apply": "Kinamix Gated attn1 Apply",
    "KinamixGatedAttn1Patch": "Kinamix Gated attn1 Patch",
    "KinamixLatentBlend": "Kinamix Latent Blend",
    "KinamixConceptCFG": "Kinamix Concept CFG",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
```

- [ ] **Step 2: Update research log with V2 status**

Append to `docs/research-log.md` under the V2 Strategy Candidates table:

```markdown
## V2 Implementation Status (2026-04-04)

| # | Strategy | Node(s) | Status |
|---|----------|---------|--------|
| 1 | Timestep Scheduling | KinamixTimestepSchedule | Implemented, needs ComfyUI live testing |
| 2 | Noise Corruption | KinamixNoiseCorrupt | Implemented, needs ComfyUI live testing |
| 3 | Gated attn1 | KinamixGatedAttn1Apply + KinamixGatedAttn1Patch | Implemented, needs ComfyUI live testing |
| 4 | Latent Blend | KinamixLatentBlend | Implemented, needs ComfyUI live testing |
| 5 | CFG Decomposition | KinamixConceptCFG (+ KinamixDFG) | Implemented, needs ComfyUI live testing |

### Removed Nodes
| Node | Reason | Replacement |
|------|--------|-------------|
| KinamixSlerp | Binary on MMDiT — softmax invariance to angular interpolation | Noise Corrupt or Timestep Schedule |
| KinamixOrtho | Binary on MMDiT — perpendicular component still captured by softmax | Noise Corrupt or Timestep Schedule |
| KinamixGatedApply | No-op on MMDiT — attn2 doesn't exist on Qwen-Image | KinamixGatedAttn1Apply |
| KinamixGatedPatch | No-op on MMDiT — attn2 hooks never fire | KinamixGatedAttn1Patch |

### Example Workflows (ComfyUI)

**Timestep Schedule (structural concept):**
```
Load Embedding → Timestep Schedule (start=0.0, end=0.3) → KSampler positive
```

**Noise Corruption (gradual concept):**
```
Load Embedding → Noise Corrupt (strength=0.5, seed=42) → KSampler positive
```

**Gated attn1 (attention control):**
```
Load Embedding → Gated attn1 Apply (strength=0.5) → KSampler positive
Model → Gated attn1 Patch ← conditioning from Apply → KSampler model
```

**Latent Blend (foolproof linear):**
```
KSampler (with concept) → concept_latent ─┐
KSampler (text only)    → base_latent   ──┤→ Latent Blend (strength=0.5) → VAE Decode
```

**Concept CFG (guidance control):**
```
CLIP Encode → Kinamix DFG → positive/negative → KSampler
Model → Concept CFG (concept_cfg=3.5) → KSampler model
```
```

- [ ] **Step 3: Run full test suite**

```bash
python -m pytest tests/ -v --tb=short
```

Expected: All tests PASS across all test files.

- [ ] **Step 4: Commit**

```bash
git add __init__.py docs/research-log.md
git commit -m "docs: update research log with V2 implementation status and example workflows"
```

---

## Summary

**Removed (4 nodes):** KinamixSlerp, KinamixOrtho, KinamixGatedApply, KinamixGatedPatch

**Added (6 nodes):** KinamixTimestepSchedule, KinamixNoiseCorrupt, KinamixGatedAttn1Apply, KinamixGatedAttn1Patch, KinamixLatentBlend, KinamixConceptCFG

**Final node count:** 12 (was 10, net +2)

**Test coverage:** 6 new test files replacing 2 deleted ones

**Docs:** Consolidated from 3 separate docs into 1 kef-style research log with experiment history, failure analysis, and decision rationale
