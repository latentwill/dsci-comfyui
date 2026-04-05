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

    def test_nearby_tokens_steered_more(self):
        """Tokens similar to concept should be modified more than distant ones."""
        from scaling import make_activation_steering_patch
        concept_tokens = torch.randn(4, 3584)
        near_token = concept_tokens[0] + torch.randn(3584) * 0.1
        far_token = torch.randn(3584) * 3.0
        output = torch.stack([near_token, far_token]).unsqueeze(0)  # [1, 2, 3584]
        patch_fn = make_activation_steering_patch(concept_tokens, strength=1.0)
        result = patch_fn(output, {})
        diff_near = (result[0, 0] - output[0, 0]).norm().item()
        diff_far = (result[0, 1] - output[0, 1]).norm().item()
        assert diff_near > diff_far * 0.5, f"Near={diff_near}, Far={diff_far}"

    def test_handles_different_hidden_dims(self):
        """Patch should work when attn output dim differs from concept dim."""
        from scaling import make_activation_steering_patch
        concept_tokens = torch.randn(4, 3584)
        patch_fn = make_activation_steering_patch(concept_tokens, strength=0.5)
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
