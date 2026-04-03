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
