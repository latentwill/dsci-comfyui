# Auto-Scale for Prompt Length Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Automatically compensate concept token magnitude when long prompts dilute their attention share, so embeddings work consistently regardless of prompt length.

**Architecture:** Add a `compute_auto_scale` function to `scaling.py` that computes a sqrt-ratio compensation factor from text sequence length vs a reference length (derived from training: ~15 text tokens). The factor multiplies with the user's manual `scale` value inside `apply_noise_corrupt`. The `KinamixApplyEmbeddingQwen` node gains an `auto_scale` boolean toggle (default on).

**Tech Stack:** Python, PyTorch, ComfyUI V1 node API

**Rationale:** DSCI embeddings were trained/previewed with short prompts (~5-8 words → ~10-15 text tokens after Qwen chat template). With 4-5 concept tokens, that's 25-33% attention share. Long prompts (80-120+ text tokens) drop concept share to 4-6%. The `scale` parameter already exists for manual compensation, but users shouldn't need to guess the right value for every prompt length. Auto-scale makes `strength=0.75` mean the same thing regardless of whether the prompt is 5 words or 50.

**Math:** `auto_factor = sqrt((text_len + num_concept) / ref_len)` where `ref_len = 20` (the ~15 text + ~5 concept regime from training previews). sqrt because norm enters the dot product linearly, but attention weight is `exp(q·k/√d)` — sqrt on the norm side ≈ linear compensation in attention space.

---

### Task 1: Add `compute_auto_scale` function with tests

**Files:**
- Modify: `scaling.py:116` (add function before `apply_noise_corrupt`)
- Test: `tests/test_noise_corrupt.py` (add `TestAutoScale` class)

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_noise_corrupt.py`:

```python
class TestAutoScale:

    def test_short_prompt_returns_one(self):
        """At reference length (~20 tokens), auto_scale should be ~1.0."""
        from scaling import compute_auto_scale
        factor = compute_auto_scale(text_seq_len=15, num_concept=5)
        assert 0.95 < factor < 1.05, f"Expected ~1.0 for ref length, got {factor}"

    def test_long_prompt_returns_greater_than_one(self):
        """Long prompts should produce auto_scale > 1."""
        from scaling import compute_auto_scale
        factor = compute_auto_scale(text_seq_len=100, num_concept=5)
        assert factor > 1.5, f"Expected >1.5 for 100 text tokens, got {factor}"

    def test_very_short_prompt_returns_less_than_one(self):
        """Very short prompts should produce auto_scale < 1 (concept already dominant)."""
        from scaling import compute_auto_scale
        factor = compute_auto_scale(text_seq_len=5, num_concept=5)
        assert factor < 1.0, f"Expected <1.0 for 5 text tokens, got {factor}"

    def test_monotonic_with_text_length(self):
        """auto_scale should increase monotonically with text length."""
        from scaling import compute_auto_scale
        factors = [compute_auto_scale(text_seq_len=n, num_concept=5) for n in [10, 30, 60, 100]]
        for i in range(len(factors) - 1):
            assert factors[i] < factors[i + 1], f"Non-monotonic: {factors}"

    def test_sqrt_relationship(self):
        """4x text tokens should produce ~2x auto_scale (sqrt)."""
        from scaling import compute_auto_scale
        f1 = compute_auto_scale(text_seq_len=15, num_concept=5)  # ref_len=20
        f4 = compute_auto_scale(text_seq_len=75, num_concept=5)  # 80/20 = 4x → sqrt = 2x
        ratio = f4 / f1
        assert 1.8 < ratio < 2.2, f"Expected ~2.0x ratio, got {ratio}"

    def test_different_concept_counts(self):
        """More concept tokens should produce slightly lower factor (they have more mass already)."""
        from scaling import compute_auto_scale
        f4 = compute_auto_scale(text_seq_len=100, num_concept=4)
        f8 = compute_auto_scale(text_seq_len=100, num_concept=8)
        assert f4 > f8, "More concept tokens = less compensation needed"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/edkennedy/Code/kinamix-embeddings-comfyui && python -m pytest tests/test_noise_corrupt.py::TestAutoScale -v`
Expected: FAIL with `ImportError: cannot import name 'compute_auto_scale'`

- [ ] **Step 3: Implement `compute_auto_scale`**

Add to `scaling.py` before the `apply_noise_corrupt` function (before line 116):

```python
# Reference sequence length: training previews use ~15 text tokens + ~5 concept tokens.
# This is the regime where scale=1.0 produces the intended attention share.
AUTO_SCALE_REF_LEN = 20


def compute_auto_scale(text_seq_len: int, num_concept: int) -> float:
    """Compute magnitude compensation factor for prompt length.

    Longer prompts dilute concept tokens' attention share because softmax
    is a competition. This returns a sqrt-ratio factor that compensates:
      - At ref_len (20 tokens total): returns 1.0
      - At 4x ref_len: returns ~2.0 (sqrt of 4)

    sqrt because token norms enter dot products linearly, but attention
    weights are exp(q·k/√d) — sqrt on norm ≈ linear in attention space.
    """
    actual_len = text_seq_len + num_concept
    return (actual_len / AUTO_SCALE_REF_LEN) ** 0.5
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/edkennedy/Code/kinamix-embeddings-comfyui && python -m pytest tests/test_noise_corrupt.py::TestAutoScale -v`
Expected: All 6 PASS

- [ ] **Step 5: Commit**

```bash
git add scaling.py tests/test_noise_corrupt.py
git commit -m "feat: add compute_auto_scale for prompt length compensation"
```

---

### Task 2: Wire auto_scale into `apply_noise_corrupt`

**Files:**
- Modify: `scaling.py:116-192` (`apply_noise_corrupt` function)
- Test: `tests/test_noise_corrupt.py` (add tests to existing `TestScale` class)

- [ ] **Step 1: Write the failing tests**

Add to `TestScale` class in `tests/test_noise_corrupt.py`:

```python
    def test_auto_scale_amplifies_long_prompt(self, make_conditioning, make_embedding_dict):
        """With auto_scale=True, long prompt should produce higher concept norms than short."""
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt

        cond_short = make_conditioning(batch_size=1, seq_len=15, hidden_dim=3584)
        r_short = apply_noise_corrupt(cond_short, embedding, strength=0.75, seed=42, auto_scale=True)
        norm_short = r_short[0][0][:, 15:, :].norm(dim=-1).mean()

        cond_long = make_conditioning(batch_size=1, seq_len=100, hidden_dim=3584)
        r_long = apply_noise_corrupt(cond_long, embedding, strength=0.75, seed=42, auto_scale=True)
        norm_long = r_long[0][0][:, 100:, :].norm(dim=-1).mean()

        assert norm_long > norm_short, "Auto-scale should boost concept norms for longer prompts"

    def test_auto_scale_false_ignores_prompt_length(self, make_conditioning, make_embedding_dict):
        """With auto_scale=False, concept norms should be identical regardless of text length."""
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt

        cond_short = make_conditioning(batch_size=1, seq_len=15, hidden_dim=3584)
        r_short = apply_noise_corrupt(cond_short, embedding, strength=0.75, seed=42, auto_scale=False)
        norm_short = r_short[0][0][:, 15:, :].norm(dim=-1).mean()

        cond_long = make_conditioning(batch_size=1, seq_len=100, hidden_dim=3584)
        r_long = apply_noise_corrupt(cond_long, embedding, strength=0.75, seed=42, auto_scale=False)
        norm_long = r_long[0][0][:, 100:, :].norm(dim=-1).mean()

        ratio = (norm_long / norm_short).item()
        assert 0.95 < ratio < 1.05, f"Expected identical norms without auto_scale, ratio={ratio}"

    def test_auto_scale_default_is_false(self, make_conditioning, make_embedding_dict):
        """Default auto_scale=False preserves backward compatibility."""
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt

        cond = make_conditioning(batch_size=1, seq_len=100, hidden_dim=3584)
        r_default = apply_noise_corrupt(cond, embedding, strength=0.75, seed=42)
        r_explicit = apply_noise_corrupt(cond, embedding, strength=0.75, seed=42, auto_scale=False)

        assert torch.allclose(r_default[0][0], r_explicit[0][0])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/edkennedy/Code/kinamix-embeddings-comfyui && python -m pytest tests/test_noise_corrupt.py::TestScale::test_auto_scale_amplifies_long_prompt tests/test_noise_corrupt.py::TestScale::test_auto_scale_false_ignores_prompt_length tests/test_noise_corrupt.py::TestScale::test_auto_scale_default_is_false -v`
Expected: FAIL with `TypeError: apply_noise_corrupt() got an unexpected keyword argument 'auto_scale'`

- [ ] **Step 3: Add `auto_scale` parameter to `apply_noise_corrupt`**

Modify `scaling.py` `apply_noise_corrupt` signature and body:

```python
def apply_noise_corrupt(
    conditioning: list,
    embedding: dict,
    strength: float,
    seed: int = 42,
    curve: float = 1.25,
    scale: float = 1.0,
    auto_scale: bool = False,
) -> list:
```

Inside the `for` loop, after `tokens = tokens.to(...)` (line 169) and before the noise generation, add the auto_scale computation:

```python
        # Auto-scale: compensate for prompt length diluting concept attention share
        if auto_scale:
            text_seq_len = cond_tensor.shape[1]
            auto_factor = compute_auto_scale(text_seq_len, num_concept)
        else:
            auto_factor = 1.0
```

Then change the scale application line (currently `corrupted = corrupted * scale`) to:

```python
        corrupted = corrupted * scale * auto_factor
```

- [ ] **Step 4: Run all noise corrupt tests**

Run: `cd /Users/edkennedy/Code/kinamix-embeddings-comfyui && python -m pytest tests/test_noise_corrupt.py -v`
Expected: All PASS (new + existing — existing tests use default `auto_scale=False` so behavior unchanged)

- [ ] **Step 5: Commit**

```bash
git add scaling.py tests/test_noise_corrupt.py
git commit -m "feat: wire auto_scale into apply_noise_corrupt for prompt length compensation"
```

---

### Task 3: Add `auto_scale` toggle to `KinamixApplyEmbeddingQwen` node

**Files:**
- Modify: `nodes.py:343-392` (`KinamixApplyEmbeddingQwen` class)
- Test: `tests/test_nodes.py` (add auto_scale node test)

- [ ] **Step 1: Check existing node tests for pattern**

Read `tests/test_nodes.py` to follow existing test patterns for the Qwen node.

- [ ] **Step 2: Write the failing test**

Add to `tests/test_nodes.py` (following existing patterns):

```python
class TestApplyEmbeddingQwenAutoScale:

    def test_auto_scale_toggle_exists(self, make_conditioning, make_embedding_dict):
        """Node should accept auto_scale parameter."""
        from nodes import KinamixApplyEmbeddingQwen
        node = KinamixApplyEmbeddingQwen()
        conditioning = make_conditioning(batch_size=1, seq_len=100, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        result = node.execute(
            conditioning=conditioning,
            embedding=embedding,
            strength=0.75,
            scale=1.0,
            seed=42,
            auto_scale=True,
        )
        assert result is not None

    def test_auto_scale_in_input_types(self):
        """auto_scale should appear in optional INPUT_TYPES."""
        from nodes import KinamixApplyEmbeddingQwen
        inputs = KinamixApplyEmbeddingQwen.INPUT_TYPES()
        assert "auto_scale" in inputs.get("optional", {}), "auto_scale missing from optional inputs"
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd /Users/edkennedy/Code/kinamix-embeddings-comfyui && python -m pytest tests/test_nodes.py::TestApplyEmbeddingQwenAutoScale -v`
Expected: FAIL

- [ ] **Step 4: Add `auto_scale` to the node**

Modify `nodes.py` `KinamixApplyEmbeddingQwen`:

In `INPUT_TYPES`, add to the `"optional"` dict:

```python
                "auto_scale": ("BOOLEAN", {"default": True}),
```

Update `execute` method signature:

```python
    def execute(self, conditioning, embedding, strength, scale, seed, curve=1.25, auto_scale=True):
        from .scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength, seed, curve, scale, auto_scale=auto_scale)
        return (result,)
```

- [ ] **Step 5: Run all tests**

Run: `cd /Users/edkennedy/Code/kinamix-embeddings-comfyui && python -m pytest tests/ -v`
Expected: All PASS

- [ ] **Step 6: Commit**

```bash
git add nodes.py tests/test_nodes.py
git commit -m "feat: add auto_scale toggle to Apply Embedding Qwen node (default on)"
```

---

### Task 4: Update documentation

**Files:**
- Modify: `docs/research-log.md` (add auto-scale section)
- Modify: `docs/nodes-reference.md` (update Apply Embedding Qwen inputs)

- [ ] **Step 1: Update research log**

Add a new section after the "Final Validation" entry in `docs/research-log.md`:

```markdown
### Auto-Scale: Prompt Length Compensation (2026-04-05)

| | |
|---|---|
| **Date** | 2026-04-05 |
| **Problem** | Long prompts (80-120+ text tokens) dilute concept attention share from ~25-33% (training regime) to ~4-6%. Embeddings trained/previewed with short prompts (~15 text tokens) lose effect with detailed prompts. |
| **Root cause** | Softmax attention is a competition. More text tokens = more competitors = less attention mass per concept token. Training previews ("a mountain landscape") produce ~15 text tokens + 5 concept = 25% share. Long descriptive prompts push concept share to single digits. |
| **Solution** | `auto_scale = sqrt((text_len + num_concept) / ref_len)` where ref_len=20 (training preview regime). Multiplied with user's `scale` value. sqrt because norm enters dot product linearly but attention is exp(q·k/√d). |
| **Parameters** | `auto_scale` boolean toggle on Apply Embedding Qwen (default: on) |
| **Examples** | 15 text tokens → factor 1.0 (no change). 100 text tokens → factor ~2.3x. 200 text tokens → factor ~3.2x. |
| **Backward compat** | `auto_scale=False` reverts to previous behavior. Existing `scale` slider still works as manual override/multiplier on top. |
```

- [ ] **Step 2: Update nodes reference**

Add `auto_scale` to the Apply Embedding Qwen entry in `docs/nodes-reference.md` with the parameter description.

- [ ] **Step 3: Commit**

```bash
git add docs/research-log.md docs/nodes-reference.md
git commit -m "docs: add auto-scale prompt length compensation to research log and node reference"
```
