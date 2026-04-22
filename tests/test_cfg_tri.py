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


class _StubCondTensor:
    """Stand-in for CONDCrossAttn — exposes `.cond` and `_copy_with`."""

    def __init__(self, cond):
        self.cond = cond

    def _copy_with(self, cond):
        return _StubCondTensor(cond)


def _make_processed_cond(seq_len: int, dim: int, num_concept: int = 0):
    """Shape of the list ComfyUI passes into sampler_cfg_function as
    `args["input_cond"]`. The cross_attn tensor has concept tokens already
    appended — the closure is expected to strip them before the 3rd forward.
    """
    total = seq_len + num_concept
    tensor = torch.randn(1, total, dim)
    return [
        {
            "model_conds": {"c_crossattn": _StubCondTensor(tensor)},
            "uuid": "test-uuid",
        }
    ]


class TestCFGTriClosureMath:
    """The cfg_fn closure implements the spec formula in epsilon space.

    ComfyUI's sampler_cfg_function contract requires epsilon-form output;
    the caller inverts via `cfg_result = x - fn(args)`. Returning x0-form
    would denoise the latent in the wrong direction (pure-noise output).
    """

    def test_formula_matches_spec_in_epsilon_space(self, stub_comfy_samplers):
        from cfg_tri_nodes import _make_cfg_tri_fn

        x = torch.full((1, 4, 8), 10.0)
        eps_full = torch.full((1, 4, 8), 5.0)      # args["cond"]
        eps_uncond = torch.full((1, 4, 8), 1.0)    # args["uncond"]
        # calc_cond_batch returns x0-form; closure converts to epsilon.
        x0_text = torch.full((1, 4, 8), 2.0)
        eps_text = x - x0_text
        stub_comfy_samplers.return_value = (x0_text,)

        cfg_fn = _make_cfg_tri_fn(num_concept=3, concept_scale=3.5)
        out = cfg_fn({
            "cond": eps_full,
            "uncond": eps_uncond,
            "cond_scale": 7.0,
            "input": x,
            "timestep": torch.tensor([0.5]),
            "model": MagicMock(),
            "model_options": {},
            "input_cond": _make_processed_cond(seq_len=10, dim=8, num_concept=3),
        })

        expected = eps_uncond + 7.0 * (eps_text - eps_uncond) + 3.5 * (eps_full - eps_text)
        assert torch.allclose(out, expected)

    def test_concept_scale_zero_collapses_to_standard_cfg(self, stub_comfy_samplers):
        """concept_scale=0 ⇒ ordinary CFG against v_text (baseline behavior)."""
        from cfg_tri_nodes import _make_cfg_tri_fn

        x = torch.full((1, 4, 8), 10.0)
        eps_full = torch.full((1, 4, 8), 5.0)
        eps_uncond = torch.full((1, 4, 8), 1.0)
        x0_text = torch.full((1, 4, 8), 2.0)
        eps_text = x - x0_text
        stub_comfy_samplers.return_value = (x0_text,)

        cfg_fn = _make_cfg_tri_fn(num_concept=3, concept_scale=0.0)
        out = cfg_fn({
            "cond": eps_full,
            "uncond": eps_uncond,
            "cond_scale": 5.0,
            "input": x,
            "timestep": torch.tensor([0.5]),
            "model": MagicMock(),
            "model_options": {},
            "input_cond": _make_processed_cond(seq_len=10, dim=8, num_concept=3),
        })

        expected = eps_uncond + 5.0 * (eps_text - eps_uncond)
        assert torch.allclose(out, expected)

    def test_round_trip_recovers_x0_cfg_result(self, stub_comfy_samplers):
        """End-to-end check: ComfyUI does `cfg_result = x - fn(args)` to
        recover x0. Verify that round-trip yields the correct x0-form CFG
        result for concept_scale=0 (which must match standard CFG)."""
        from cfg_tri_nodes import _make_cfg_tri_fn

        x = torch.full((1, 4, 8), 10.0)
        x0_full = torch.full((1, 4, 8), 5.0)
        x0_uncond = torch.full((1, 4, 8), 1.0)
        x0_text = torch.full((1, 4, 8), 2.0)
        stub_comfy_samplers.return_value = (x0_text,)

        cfg_fn = _make_cfg_tri_fn(num_concept=3, concept_scale=0.0)
        eps_out = cfg_fn({
            "cond": x - x0_full,
            "uncond": x - x0_uncond,
            "cond_scale": 4.0,
            "input": x,
            "timestep": torch.tensor([0.5]),
            "model": MagicMock(),
            "model_options": {},
            "input_cond": _make_processed_cond(seq_len=10, dim=8, num_concept=3),
        })
        cfg_result_x0 = x - eps_out
        expected_x0 = x0_uncond + 4.0 * (x0_text - x0_uncond)
        assert torch.allclose(cfg_result_x0, expected_x0)


class TestCFGTriTelemetry:
    """Exp 30 sanity check: the closure must expose call_count so we can
    verify the sampler hook actually fires on MMDiT."""

    def test_call_count_starts_at_zero(self, stub_comfy_samplers):
        from cfg_tri_nodes import _make_cfg_tri_fn

        cfg_fn = _make_cfg_tri_fn(num_concept=3, concept_scale=1.0)
        assert cfg_fn.call_count == 0

    def test_call_count_increments_on_invocation(self, stub_comfy_samplers):
        from cfg_tri_nodes import _make_cfg_tri_fn

        cfg_fn = _make_cfg_tri_fn(num_concept=3, concept_scale=1.0)
        args = {
            "cond": torch.zeros(1, 4, 8),
            "uncond": torch.zeros(1, 4, 8),
            "cond_scale": 1.0,
            "input": torch.zeros(1, 4, 8),
            "timestep": torch.tensor([0.5]),
            "model": MagicMock(),
            "model_options": {},
            "input_cond": _make_processed_cond(seq_len=10, dim=8, num_concept=3),
        }
        cfg_fn(args)
        cfg_fn(args)
        cfg_fn(args)
        assert cfg_fn.call_count == 3


class TestStripConceptFromProcessedCond:
    """The closure slices trailing num_concept tokens off the processed cond
    before forwarding — this is the fix for the raw-vs-processed mismatch
    that crashed inside calc_cond_batch with 'list indices must be
    integers or slices, not str'."""

    def test_slices_trailing_concept_tokens(self):
        from cfg_tri_nodes import _strip_concept_from_processed_cond

        processed = _make_processed_cond(seq_len=10, dim=8, num_concept=5)
        full_tensor = processed[0]["model_conds"]["c_crossattn"].cond

        stripped = _strip_concept_from_processed_cond(processed, num_concept=5)
        stripped_tensor = stripped[0]["model_conds"]["c_crossattn"].cond

        assert stripped_tensor.shape == (1, 10, 8)
        assert torch.allclose(stripped_tensor, full_tensor[:, :10, :])

    def test_does_not_mutate_input(self):
        from cfg_tri_nodes import _strip_concept_from_processed_cond

        processed = _make_processed_cond(seq_len=10, dim=8, num_concept=5)
        original = processed[0]["model_conds"]["c_crossattn"].cond.clone()

        _strip_concept_from_processed_cond(processed, num_concept=5)

        assert torch.allclose(
            processed[0]["model_conds"]["c_crossattn"].cond, original
        )

    def test_passes_through_conds_shorter_than_num_concept(self):
        """Pooled outputs, scalars, etc. — anything whose seq dim is
        <= num_concept shouldn't get sliced."""
        from cfg_tri_nodes import _strip_concept_from_processed_cond

        pooled = _StubCondTensor(torch.randn(1, 768))  # 2D — no seq dim
        short = _StubCondTensor(torch.randn(1, 3, 8))  # seq=3, num_concept=5
        processed = [
            {
                "model_conds": {"pooled": pooled, "short": short},
                "uuid": "x",
            }
        ]

        stripped = _strip_concept_from_processed_cond(processed, num_concept=5)
        assert stripped[0]["model_conds"]["pooled"].cond.shape == (1, 768)
        assert stripped[0]["model_conds"]["short"].cond.shape == (1, 3, 8)

    def test_slices_encoder_hidden_states_mask(self):
        """When the cond carries an attention mask alongside the tensor,
        the trailing num_concept entries of the mask must come off too."""
        from cfg_tri_nodes import _strip_concept_from_processed_cond

        cross = _StubCondTensor(torch.randn(1, 15, 8))  # 10 text + 5 concept
        mask = torch.ones(1, 15, dtype=torch.long)
        processed = [
            {
                "model_conds": {"c_crossattn": cross},
                "encoder_hidden_states_mask": mask,
                "uuid": "x",
            }
        ]

        stripped = _strip_concept_from_processed_cond(processed, num_concept=5)
        assert stripped[0]["encoder_hidden_states_mask"].shape == (1, 10)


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

    def test_end_to_end_closure_consumes_processed_input_cond(self, stub_comfy_samplers):
        """Regression test: the closure must accept ComfyUI's real
        input_cond shape (list of dicts with model_conds) without raising
        the 'list indices must be integers or slices, not str' error that
        bit Exp 30's first run."""
        from cfg_tri_nodes import KinamixCFGTriApply

        node = KinamixCFGTriApply()
        model, positive, embedding = self._make_node_inputs(num_concept=4)
        patched, _ = node.execute(model, positive, embedding, concept_scale=1.5)

        cfg_fn = patched.set_model_sampler_cfg_function.call_args[0][0]

        x = torch.full((1, 4, 8), 10.0)
        eps_full = torch.full((1, 4, 8), 5.0)
        eps_uncond = torch.full((1, 4, 8), 1.0)
        x0_text = torch.full((1, 4, 8), 2.0)
        eps_text = x - x0_text
        stub_comfy_samplers.return_value = (x0_text,)

        input_cond = _make_processed_cond(seq_len=10, dim=8, num_concept=4)
        out = cfg_fn({
            "cond": eps_full,
            "uncond": eps_uncond,
            "cond_scale": 4.0,
            "input": x,
            "timestep": torch.tensor([0.5]),
            "model": MagicMock(),
            "model_options": {},
            "input_cond": input_cond,
        })

        # Verify calc_cond_batch received a stripped text-only cond.
        call_conds = stub_comfy_samplers.call_args[0][1]
        stripped_tensor = call_conds[0][0]["model_conds"]["c_crossattn"].cond
        assert stripped_tensor.shape == (1, 10, 8)

        expected = eps_uncond + 4.0 * (eps_text - eps_uncond) + 1.5 * (eps_full - eps_text)
        assert torch.allclose(out, expected)

    def test_node_registered(self):
        from cfg_tri_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

        assert "KinamixCFGTriApply" in NODE_CLASS_MAPPINGS
        assert "KinamixCFGTriApply" in NODE_DISPLAY_NAME_MAPPINGS
