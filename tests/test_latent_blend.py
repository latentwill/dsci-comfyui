# tests/test_latent_blend.py
"""Tests for latent blending — interpolate between two sampled latents."""

import torch
import pytest


class TestLatentBlend:

    def test_strength_zero_returns_base(self):
        from scaling import apply_latent_blend
        base = {"samples": torch.randn(1, 4, 64, 64)}
        concept = {"samples": torch.randn(1, 4, 64, 64)}
        result = apply_latent_blend(base, concept, strength=0.0)
        assert torch.allclose(result["samples"], base["samples"])

    def test_strength_one_returns_concept(self):
        from scaling import apply_latent_blend
        base = {"samples": torch.randn(1, 4, 64, 64)}
        concept = {"samples": torch.randn(1, 4, 64, 64)}
        result = apply_latent_blend(base, concept, strength=1.0)
        assert torch.allclose(result["samples"], concept["samples"])

    def test_strength_half_is_midpoint(self):
        from scaling import apply_latent_blend
        base = {"samples": torch.ones(1, 4, 64, 64) * 2.0}
        concept = {"samples": torch.ones(1, 4, 64, 64) * 4.0}
        result = apply_latent_blend(base, concept, strength=0.5)
        expected = torch.ones(1, 4, 64, 64) * 3.0
        assert torch.allclose(result["samples"], expected)

    def test_output_shape_matches(self):
        from scaling import apply_latent_blend
        base = {"samples": torch.randn(1, 4, 64, 64)}
        concept = {"samples": torch.randn(1, 4, 64, 64)}
        result = apply_latent_blend(base, concept, strength=0.5)
        assert result["samples"].shape == base["samples"].shape

    def test_preserves_non_sample_keys(self):
        from scaling import apply_latent_blend
        base = {"samples": torch.randn(1, 4, 64, 64), "noise_mask": torch.ones(1, 1, 64, 64)}
        concept = {"samples": torch.randn(1, 4, 64, 64)}
        result = apply_latent_blend(base, concept, strength=0.5)
        assert "noise_mask" in result
        assert torch.allclose(result["noise_mask"], base["noise_mask"])

    def test_linear_interpolation(self):
        from scaling import apply_latent_blend
        base = {"samples": torch.randn(1, 4, 32, 32)}
        concept = {"samples": torch.randn(1, 4, 32, 32)}
        s = 0.3
        result = apply_latent_blend(base, concept, strength=s)
        expected = (1.0 - s) * base["samples"] + s * concept["samples"]
        assert torch.allclose(result["samples"], expected)
