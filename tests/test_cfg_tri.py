"""Tests for KinamixCFGTriApply — Exp 30 verification.

Covers the spec formula
    v = v_uncond + cfg*(v_text - v_uncond) + concept_scale*(v_full - v_text)
and the closure telemetry needed to confirm the sampler hook fires on MMDiT.
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest
import torch


@pytest.fixture
def stub_comfy_samplers():
    """Install a fake `comfy.samplers.calc_cond_batch` so the closure runs.

    Returns the MagicMock so tests can assert call args / override return.
    """
    stub = MagicMock()
    # Default: echo a deterministic v_text that differs from v_full/v_uncond
    # so the formula is exercised with non-zero residuals.
    stub.return_value = (torch.full((1, 4, 8), 2.0),)

    comfy_pkg = sys.modules.get("comfy") or types.ModuleType("comfy")
    samplers_mod = types.ModuleType("comfy.samplers")
    samplers_mod.calc_cond_batch = stub
    comfy_pkg.samplers = samplers_mod
    sys.modules["comfy"] = comfy_pkg
    sys.modules["comfy.samplers"] = samplers_mod

    yield stub

    # Leave stubs in place for other tests in this session — harmless.


class TestCFGTriClosureMath:
    """The cfg_fn closure implements the spec formula exactly."""

    def test_formula_matches_spec(self, stub_comfy_samplers):
        from cfg_tri_nodes import _make_cfg_tri_fn

        v_full = torch.full((1, 4, 8), 5.0)
        v_uncond = torch.full((1, 4, 8), 1.0)
        v_text = torch.full((1, 4, 8), 2.0)
        stub_comfy_samplers.return_value = (v_text,)

        cfg_fn = _make_cfg_tri_fn(text_only_cond=["stub_cond"], concept_scale=3.5)
        out = cfg_fn({
            "cond_denoised": v_full,
            "uncond_denoised": v_uncond,
            "cond_scale": 7.0,
            "input": torch.zeros(1, 4, 8),
            "timestep": torch.tensor([0.5]),
            "model": MagicMock(),
            "model_options": {},
        })

        expected = v_uncond + 7.0 * (v_text - v_uncond) + 3.5 * (v_full - v_text)
        assert torch.allclose(out, expected)

    def test_concept_scale_zero_collapses_to_standard_cfg(self, stub_comfy_samplers):
        """concept_scale=0 ⇒ ordinary CFG against v_text (baseline behavior)."""
        from cfg_tri_nodes import _make_cfg_tri_fn

        v_full = torch.full((1, 4, 8), 5.0)
        v_uncond = torch.full((1, 4, 8), 1.0)
        v_text = torch.full((1, 4, 8), 2.0)
        stub_comfy_samplers.return_value = (v_text,)

        cfg_fn = _make_cfg_tri_fn(text_only_cond=["stub"], concept_scale=0.0)
        out = cfg_fn({
            "cond_denoised": v_full,
            "uncond_denoised": v_uncond,
            "cond_scale": 5.0,
            "input": torch.zeros(1, 4, 8),
            "timestep": torch.tensor([0.5]),
            "model": MagicMock(),
            "model_options": {},
        })

        expected = v_uncond + 5.0 * (v_text - v_uncond)
        assert torch.allclose(out, expected)

    def test_accepts_cond_uncond_key_aliases(self, stub_comfy_samplers):
        """Newer ComfyUI uses `cond`/`uncond`; older used `*_denoised`. Both work."""
        from cfg_tri_nodes import _make_cfg_tri_fn

        v_full = torch.full((1, 4, 8), 5.0)
        v_uncond = torch.full((1, 4, 8), 1.0)
        v_text = torch.full((1, 4, 8), 2.0)
        stub_comfy_samplers.return_value = (v_text,)

        cfg_fn = _make_cfg_tri_fn(text_only_cond=["stub"], concept_scale=1.0)
        out = cfg_fn({
            "cond": v_full,
            "uncond": v_uncond,
            "cond_scale": 3.0,
            "input": torch.zeros(1, 4, 8),
            "timestep": torch.tensor([0.5]),
            "model": MagicMock(),
            "model_options": {},
        })
        expected = v_uncond + 3.0 * (v_text - v_uncond) + 1.0 * (v_full - v_text)
        assert torch.allclose(out, expected)


class TestCFGTriTelemetry:
    """Exp 30 sanity check: the closure must expose call_count so we can
    verify the sampler hook actually fires on MMDiT."""

    def test_call_count_starts_at_zero(self, stub_comfy_samplers):
        from cfg_tri_nodes import _make_cfg_tri_fn

        cfg_fn = _make_cfg_tri_fn(text_only_cond=["stub"], concept_scale=1.0)
        assert cfg_fn.call_count == 0

    def test_call_count_increments_on_invocation(self, stub_comfy_samplers):
        from cfg_tri_nodes import _make_cfg_tri_fn

        cfg_fn = _make_cfg_tri_fn(text_only_cond=["stub"], concept_scale=1.0)
        args = {
            "cond_denoised": torch.zeros(1, 4, 8),
            "uncond_denoised": torch.zeros(1, 4, 8),
            "cond_scale": 1.0,
            "input": torch.zeros(1, 4, 8),
            "timestep": torch.tensor([0.5]),
            "model": MagicMock(),
            "model_options": {},
        }
        cfg_fn(args)
        cfg_fn(args)
        cfg_fn(args)
        assert cfg_fn.call_count == 3


class TestAppendConcept:
    """Concept tokens are appended at full trained magnitude (no scaling)."""

    def test_concept_appended_unchanged(self):
        from cfg_tri_nodes import _append_concept

        tokens = torch.randn(5, 8)
        embedding = {"tokens": tokens}
        cond_tensor = torch.randn(1, 32, 8)
        conditioning = [(cond_tensor, {})]

        out = _append_concept(conditioning, embedding)
        out_tensor, _ = out[0]

        assert out_tensor.shape == (1, 37, 8)
        assert torch.allclose(out_tensor[:, :32, :], cond_tensor)
        assert torch.allclose(out_tensor[:, 32:, :], tokens.unsqueeze(0))

    def test_mask_extended_for_concept_tokens(self):
        from cfg_tri_nodes import _append_concept

        tokens = torch.randn(3, 8)
        embedding = {"tokens": tokens}
        cond_tensor = torch.randn(1, 10, 8)
        mask = torch.zeros(1, 10, dtype=torch.long)
        conditioning = [(cond_tensor, {"encoder_hidden_states_mask": mask})]

        out = _append_concept(conditioning, embedding)
        _, meta = out[0]
        extended = meta["encoder_hidden_states_mask"]

        assert extended.shape == (1, 13)
        assert torch.all(extended[:, 10:] == 1)

    def test_original_conditioning_not_mutated(self):
        """Deep copy: mutating output doesn't affect the input."""
        from cfg_tri_nodes import _append_concept

        tokens = torch.randn(2, 8)
        embedding = {"tokens": tokens}
        cond_tensor = torch.randn(1, 4, 8)
        orig = cond_tensor.clone()
        conditioning = [(cond_tensor, {})]

        _ = _append_concept(conditioning, embedding)
        assert torch.allclose(conditioning[0][0], orig)


class TestKinamixCFGTriApply:
    """The node validates dims and wires the closure onto the model."""

    def _make_node_inputs(self, cond_dim=8, emb_dim=8, num_concept=4):
        positive = [(torch.randn(1, 32, cond_dim), {})]
        embedding = {
            "tokens": torch.randn(num_concept, emb_dim),
            "encoder": "qwen-image",
        }
        model = MagicMock()
        model.clone.return_value = MagicMock()
        return model, positive, embedding

    def test_execute_returns_model_and_positive(self, stub_comfy_samplers):
        from cfg_tri_nodes import KinamixCFGTriApply

        node = KinamixCFGTriApply()
        model, positive, embedding = self._make_node_inputs()
        patched, pos_out = node.execute(model, positive, embedding, concept_scale=3.5)

        assert patched is model.clone.return_value
        # positive should be original + concept tokens appended
        assert pos_out[0][0].shape == (1, 36, 8)

    def test_execute_sets_sampler_cfg_function(self, stub_comfy_samplers):
        from cfg_tri_nodes import KinamixCFGTriApply

        node = KinamixCFGTriApply()
        model, positive, embedding = self._make_node_inputs()
        patched, _ = node.execute(model, positive, embedding, concept_scale=2.0)

        patched.set_model_sampler_cfg_function.assert_called_once()
        cfg_fn = patched.set_model_sampler_cfg_function.call_args[0][0]
        assert callable(cfg_fn)
        assert cfg_fn.call_count == 0  # telemetry attribute present

    def test_dim_mismatch_raises(self):
        from cfg_tri_nodes import KinamixCFGTriApply

        node = KinamixCFGTriApply()
        model, positive, embedding = self._make_node_inputs(cond_dim=8, emb_dim=16)
        with pytest.raises(ValueError, match="doesn't match"):
            node.execute(model, positive, embedding, concept_scale=1.0)

    def test_input_schema_has_two_knobs(self):
        """KSampler.cfg (text guidance) and concept_scale (concept strength)
        must be independent — the node owns concept_scale only."""
        from cfg_tri_nodes import KinamixCFGTriApply

        schema = KinamixCFGTriApply.INPUT_TYPES()
        required = schema["required"]
        assert "concept_scale" in required
        # Node does NOT expose a cfg input — the downstream KSampler owns it.
        assert "cfg" not in required

    def test_node_registered(self):
        from cfg_tri_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

        assert "KinamixCFGTriApply" in NODE_CLASS_MAPPINGS
        assert "KinamixCFGTriApply" in NODE_DISPLAY_NAME_MAPPINGS
