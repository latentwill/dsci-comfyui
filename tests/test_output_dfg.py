# tests/test_output_dfg.py
"""Tests for Output DFG multi-conditioning strategy.

Creates two conditioning entries per input entry:
  Entry A: text + concept tokens, strength=s
  Entry B: text only,             strength=1-s

ComfyUI's calc_cond_batch blends model outputs weighted by strength,
giving perfectly linear concept contribution: cfg * s * (ε_concept - ε_text).
"""

import torch
import pytest


class TestOutputDFG:

    def test_returns_two_conditioning_entries(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        assert len(result) == 2

    def test_entry_a_has_concept_tokens(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        cond_a, _ = result[0]
        assert cond_a.shape[1] == 36  # 32 + 4

    def test_entry_b_is_text_only(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        cond_b, _ = result[1]
        assert cond_b.shape[1] == 32

    def test_entry_a_strength_metadata(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.7)
        _, meta_a = result[0]
        assert meta_a["strength"] == pytest.approx(0.7)

    def test_entry_b_strength_metadata(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.7)
        _, meta_b = result[1]
        assert meta_b["strength"] == pytest.approx(0.3)

    def test_strengths_sum_to_one(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
            result = apply_output_dfg(conditioning, embedding, strength=s)
            _, meta_a = result[0]
            _, meta_b = result[1]
            assert meta_a["strength"] + meta_b["strength"] == pytest.approx(1.0)

    def test_strength_zero_entry_a_weight_zero(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.0)
        _, meta_a = result[0]
        _, meta_b = result[1]
        assert meta_a["strength"] == pytest.approx(0.0)
        assert meta_b["strength"] == pytest.approx(1.0)

    def test_strength_one_entry_b_weight_zero(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=1.0)
        _, meta_a = result[0]
        _, meta_b = result[1]
        assert meta_a["strength"] == pytest.approx(1.0)
        assert meta_b["strength"] == pytest.approx(0.0)

    def test_concept_tokens_at_full_strength_in_entry_a(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.6)
        cond_a, _ = result[0]
        concept_positions = cond_a[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_text_tokens_preserved_in_both_entries(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        cond_a, _ = result[0]
        cond_b, _ = result[1]
        assert torch.allclose(cond_a[:, :32, :], original_text)
        assert torch.allclose(cond_b[:, :32, :], original_text)

    def test_masks_extended_for_entry_a(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        _, meta_a = result[0]
        assert meta_a["cross_attn_mask"].shape[1] == 36

    def test_masks_unchanged_for_entry_b(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        _, meta_b = result[1]
        assert meta_b["cross_attn_mask"].shape[1] == 32

    def test_pooled_output_preserved(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_pooled = conditioning[0][1]["pooled_output"].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_output_dfg
        result = apply_output_dfg(conditioning, embedding, strength=0.5)
        _, meta_a = result[0]
        _, meta_b = result[1]
        assert torch.allclose(meta_a["pooled_output"], original_pooled)
        assert torch.allclose(meta_b["pooled_output"], original_pooled)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_output_dfg
        with pytest.raises(ValueError, match="doesn't match"):
            apply_output_dfg(conditioning, embedding, strength=0.5)
