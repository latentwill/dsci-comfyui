# tests/test_cfg_decomp.py
"""Tests for CFG decomposition — concept-specific guidance scaling."""

import torch
import pytest


class TestConceptCFGFunction:

    def test_returns_callable(self):
        from scaling import make_concept_cfg_function
        fn = make_concept_cfg_function(concept_cfg=2.0)
        assert callable(fn)

    def test_concept_cfg_scales_guidance(self):
        from scaling import make_concept_cfg_function
        fn = make_concept_cfg_function(concept_cfg=2.0)
        cond = torch.randn(1, 4, 64, 64)
        uncond = torch.zeros(1, 4, 64, 64)
        args = {
            "cond_denoised": cond,
            "uncond_denoised": uncond,
            "cond_scale": 7.0,
            "timestep": torch.tensor([500.0]),
        }
        result = fn(args)
        expected = uncond + 2.0 * (cond - uncond)
        assert torch.allclose(result, expected)

    def test_concept_cfg_zero_returns_uncond(self):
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

    def test_concept_cfg_one_equals_cond(self):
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
        expected = uncond + 1.0 * (cond - uncond)
        assert torch.allclose(result, expected)

    def test_output_shape_matches(self):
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
