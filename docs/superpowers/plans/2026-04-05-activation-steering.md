# Activation Steering for Concept Injection — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Inject concept direction as a residual into attention output at every transformer block, bypassing softmax competition entirely. Works on ALL tokens (image + text), independent of prompt length.

**Architecture:** Two-node pattern (Apply + Patch) matching existing V-Only and Gated attn1 nodes. The Apply node prepares conditioning with concept metadata. The Patch node clones the model and registers an `attn1_output_patch` that adds a scaled concept direction residual to the attention output. The concept direction is projected from 3584-dim conditioning space to the model's inner dim via mean-pooling concept tokens.

**Tech Stack:** Python, PyTorch, ComfyUI V1 node API, `set_model_attn1_output_patch`

**Why this is different from previous model patches:** Previous patches (Exp 4, 5, 11, 12, 14) manipulated attention *inputs* (K, V) or *weights* — all fighting softmax. This manipulates the attention *output* — a residual added AFTER softmax has already computed. Softmax competition is irrelevant. The concept signal enters the generation pathway directly, affecting all tokens (image + text) at every transformer block.

---

### Task 1: Add `make_activation_steering_patch` to scaling.py

**Files:**
- Modify: `scaling.py` (add function after existing patch functions, before `apply_noise_corrupt`)
- Test: `tests/test_activation_steering.py` (new file)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_activation_steering.py`:

```python
# tests/test_activation_steering.py
"""Tests for activation steering — concept residual injection on attn1 output."""

import torch
import pytest


class TestActivationSteeringPatch:

    def test_patch_returns_modified_output(self):
        """Patch should return output with concept residual added."""
        from scaling import make_activation_steering_patch
        concept_tokens = torch.randn(4, 3584)
        patch_fn = make_activation_steering_patch(concept_tokens, strength=0.5)
        # Simulate attn1 output: [B, seq_len, hidden_dim]
        # In MMDiT, hidden_dim is the model's inner dim (e.g., 3072)
        # but concept_tokens are 3584 — the patch must handle dim mismatch
        output = torch.randn(1, 100, 3584)
        result = patch_fn(output, {})
        assert result.shape == output.shape
        assert not torch.allclose(result, output), "Patch should modify output"

    def test_strength_zero_returns_unchanged(self):
        """At strength=0, output should be unchanged."""
        from scaling import make_activation_steering_patch
        concept_tokens = torch.randn(4, 3584)
        patch_fn = make_activation_steering_patch(concept_tokens, strength=0.0)
        output = torch.randn(1, 100, 3584)
        result = patch_fn(output, {})
        assert torch.allclose(result, output)

    def test_strength_scales_residual(self):
        """Higher strength should produce larger difference from original."""
        from scaling import make_activation_steering_patch
        concept_tokens = torch.randn(4, 3584)
        output = torch.randn(1, 100, 3584)

        patch_low = make_activation_steering_patch(concept_tokens, strength=0.1)
        patch_high = make_activation_steering_patch(concept_tokens, strength=0.9)

        diff_low = (patch_low(output.clone(), {}) - output).norm()
        diff_high = (patch_high(output.clone(), {}) - output).norm()
        assert diff_high > diff_low

    def test_residual_direction_matches_concept(self):
        """The added residual should point in the concept mean direction."""
        from scaling import make_activation_steering_patch
        import torch.nn.functional as F
        concept_tokens = torch.randn(4, 3584)
        concept_mean = F.normalize(concept_tokens.mean(dim=0), dim=0)
        patch_fn = make_activation_steering_patch(concept_tokens, strength=1.0)
        output = torch.zeros(1, 10, 3584)  # zero output so residual is pure
        result = patch_fn(output, {})
        # Each position should point in concept mean direction
        result_dir = F.normalize(result[0, 0], dim=0)
        sim = F.cosine_similarity(result_dir.unsqueeze(0), concept_mean.unsqueeze(0))
        assert sim.item() > 0.99, f"Expected concept direction, got sim={sim.item()}"

    def test_handles_different_hidden_dims(self):
        """Patch should work when attn output dim differs from concept dim."""
        from scaling import make_activation_steering_patch
        concept_tokens = torch.randn(4, 3584)
        patch_fn = make_activation_steering_patch(concept_tokens, strength=0.5)
        # Model inner dim might be 3072 (different from conditioning 3584)
        output = torch.randn(1, 100, 3072)
        result = patch_fn(output, {})
        assert result.shape == output.shape

    def test_deterministic(self):
        """Same inputs should produce same outputs."""
        from scaling import make_activation_steering_patch
        concept_tokens = torch.randn(4, 3584)
        patch_fn = make_activation_steering_patch(concept_tokens, strength=0.5)
        output = torch.randn(1, 100, 3584)
        r1 = patch_fn(output.clone(), {})
        r2 = patch_fn(output.clone(), {})
        assert torch.allclose(r1, r2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/edkennedy/Code/kinamix-embeddings-comfyui && python3 -m pytest tests/test_activation_steering.py -v`
Expected: FAIL with `ImportError: cannot import name 'make_activation_steering_patch'`

- [ ] **Step 3: Implement `make_activation_steering_patch`**

Add to `scaling.py` after `make_corridor_kv_attn1_patch` (after line 324) and before `apply_noise_corrupt`:

```python
def make_activation_steering_patch(concept_tokens, strength: float):
    """Create an attn1 output patch that adds concept direction as a residual.

    Instead of fighting softmax (which controls attention weights), this adds
    the concept direction AFTER attention has computed. The concept signal
    enters the generation pathway directly, affecting all tokens (image + text)
    at every transformer block.

    The concept direction is the normalized mean of concept tokens, scaled
    by strength and the output's typical magnitude.

    Args:
        concept_tokens: Concept embedding tokens, shape [num_concept, D]
        strength: How much concept direction to add (0.0 = none, 1.0 = full)

    Returns:
        Callable(output, extra_options) → output tensor
    """
    import torch.nn.functional as F

    # Precompute concept direction (normalized mean of concept tokens)
    concept_dir = F.normalize(concept_tokens.mean(dim=0), dim=0)  # [D]
    call_count = [0]

    def patch(output, extra_options):
        if strength < 1e-6:
            return output

        call_count[0] += 1
        if call_count[0] <= 3:
            print(f"[Kinamix Activation Steering] PATCH FIRED #{call_count[0]}: "
                  f"output={list(output.shape)}, strength={strength:.3f}")
        elif call_count[0] == 4:
            print(f"[Kinamix Activation Steering] (suppressing further logs)")

        # Project concept direction to output dim if needed
        out_dim = output.shape[-1]
        concept_d = concept_dir.shape[0]

        if out_dim == concept_d:
            direction = concept_dir.to(device=output.device, dtype=output.dtype)
        elif out_dim < concept_d:
            # Truncate concept direction to match smaller model dim
            direction = concept_dir[:out_dim].to(device=output.device, dtype=output.dtype)
            direction = F.normalize(direction, dim=0)
        else:
            # Pad with zeros if model dim is larger
            direction = torch.zeros(out_dim, device=output.device, dtype=output.dtype)
            direction[:concept_d] = concept_dir.to(device=output.device, dtype=output.dtype)
            direction = F.normalize(direction, dim=0)

        # Scale residual by output magnitude so it's proportional
        out_norm = output.norm(dim=-1, keepdim=True).mean()
        residual = strength * direction * out_norm

        return output + residual

    return patch
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/edkennedy/Code/kinamix-embeddings-comfyui && python3 -m pytest tests/test_activation_steering.py -v`
Expected: All 6 PASS

- [ ] **Step 5: Run all existing tests to check nothing broke**

Run: `cd /Users/edkennedy/Code/kinamix-embeddings-comfyui && python3 -m pytest tests/ -v`

- [ ] **Step 6: Commit**

```bash
git add scaling.py tests/test_activation_steering.py
git commit -m "feat: add make_activation_steering_patch for concept residual injection"
```

---

### Task 2: Add Apply + Patch nodes for Activation Steering

**Files:**
- Modify: `nodes.py` (add two new node classes after `KinamixCorridorKVPatch`)
- Modify: `__init__.py` (register new nodes)

- [ ] **Step 1: Read `__init__.py` to understand node registration**

Read the file to find how existing nodes are registered, then add the two new nodes.

- [ ] **Step 2: Add `KinamixActivationSteeringApply` node to `nodes.py`**

Add after the Corridor KV nodes:

```python
class KinamixActivationSteeringApply:
    """Activation Steering Apply — prepare concept for residual injection.

    Stores concept tokens and strength in conditioning metadata.
    Must be paired with Kinamix Activation Steering Patch on the model.

    Unlike attention-based methods that fight softmax, activation steering
    adds concept direction as a residual to attention OUTPUT at every
    transformer block. Works on all tokens (image + text), independent
    of prompt length.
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
                    "default": 0.1, "min": 0.0, "max": 1.0,
                    "step": 0.01, "round": 0.001,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        import copy
        result = copy.deepcopy(conditioning)
        for i, (cond_tensor, metadata) in enumerate(result):
            metadata["kinamix_steering_tokens"] = embedding["tokens"]
            metadata["kinamix_steering_strength"] = strength
            result[i] = (cond_tensor, metadata)
        return (result,)


class KinamixActivationSteeringPatch:
    """Activation Steering Model Patch — concept residual at every block.

    Patches attn1 OUTPUT (post-attention) to add concept direction as a
    residual to all tokens. Bypasses softmax — concept enters generation
    pathway directly regardless of prompt length.

    Requires conditioning prepared by Kinamix Activation Steering Apply.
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
        from .scaling import make_activation_steering_patch

        _, metadata = conditioning[0]
        concept_tokens = metadata.get("kinamix_steering_tokens")
        strength = metadata.get("kinamix_steering_strength", 0.0)

        if concept_tokens is None:
            print("[Kinamix Activation Steering] Warning: no concept tokens found. "
                  "Use Kinamix Activation Steering Apply first.")
            return (model,)

        print(f"[Kinamix Activation Steering] Patching attn1 output: "
              f"strength={strength:.3f}")

        patched = model.clone()
        patch_fn = make_activation_steering_patch(concept_tokens, strength)
        patched.set_model_attn1_output_patch(patch_fn)

        return (patched,)
```

- [ ] **Step 3: Register nodes in `__init__.py`**

Add `KinamixActivationSteeringApply` and `KinamixActivationSteeringPatch` to the node mappings, following the existing pattern for V-Only and Gated attn1 nodes.

- [ ] **Step 4: Run all tests**

Run: `cd /Users/edkennedy/Code/kinamix-embeddings-comfyui && python3 -m pytest tests/ -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add nodes.py __init__.py
git commit -m "feat: add Activation Steering Apply + Patch nodes"
```

---

### Task 3: Update documentation

**Files:**
- Modify: `docs/research-log.md` (add Experiment 22: Activation Steering)
- Modify: `docs/nodes-reference.md` (add new nodes)

- [ ] **Step 1: Add experiment entry to research log**

Add after the V3 strategies section:

```markdown
### Experiment 22: Activation Steering — Concept Residual Injection (2026-04-05)

| | |
|---|---|
| **Date** | 2026-04-05 |
| **Method** | Add normalized concept mean direction as a residual to attn1 OUTPUT at every transformer block. Bypasses softmax entirely — concept enters generation pathway directly. |
| **Where** | Model patch — attn1_output_patch (post-attention residual) |
| **Mechanism** | `output += strength * concept_dir * output_norm`. Applied to ALL tokens (image + text) at every block. |
| **Why different from previous patches** | Exp 4/5/11/12/14 all manipulated attention INPUTS (K, V) or WEIGHTS — fighting softmax. This operates on attention OUTPUT — after softmax has already computed. No softmax competition. |
| **Expected behavior** | Concept influence independent of prompt length. Same strength = same concept effect whether 15 or 2000 text tokens. |
| **Risk** | Concept direction in 3584-dim conditioning space may not translate to the model's inner representation space. Residual may be too subtle or too disruptive. Default strength=0.1 (very gentle start). |
```

- [ ] **Step 2: Add nodes to reference doc**

Add Activation Steering Apply and Patch to `docs/nodes-reference.md`.

- [ ] **Step 3: Commit**

```bash
git add docs/research-log.md docs/nodes-reference.md
git commit -m "docs: add Experiment 22 activation steering and node reference"
```
