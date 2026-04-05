"""Tests for apply_output_dfg_corrupt (Output DFG + Noise Corruption)."""

from __future__ import annotations

import copy

import pytest
import torch

from scaling import apply_output_dfg_corrupt


class TestOutputDFGCorruptEntryStructure:
    """Verify the two-entry structure: Entry A (corrupted concept) + Entry B (text only)."""

    def test_returns_two_entries_per_input(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning()
        emb = make_embedding_dict()
        result = apply_output_dfg_corrupt(cond, emb, strength=0.5)
        assert len(result) == 2

    def test_returns_four_entries_for_two_inputs(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning()
        cond = cond + copy.deepcopy(cond)  # two conditioning entries
        emb = make_embedding_dict()
        result = apply_output_dfg_corrupt(cond, emb, strength=0.5)
        assert len(result) == 4

    def test_entry_a_has_concept_tokens_appended(self, make_conditioning, make_embedding_dict):
        seq_len = 77
        num_tokens = 4
        cond = make_conditioning(seq_len=seq_len)
        emb = make_embedding_dict(num_tokens=num_tokens)
        result = apply_output_dfg_corrupt(cond, emb, strength=0.5)
        entry_a_tensor = result[0][0]
        assert entry_a_tensor.shape[1] == seq_len + num_tokens

    def test_entry_b_is_text_only(self, make_conditioning, make_embedding_dict):
        seq_len = 77
        cond = make_conditioning(seq_len=seq_len)
        emb = make_embedding_dict()
        result = apply_output_dfg_corrupt(cond, emb, strength=0.5)
        entry_b_tensor = result[1][0]
        assert entry_b_tensor.shape[1] == seq_len


class TestOutputDFGCorruptStrengths:
    """Verify complementary strength metadata on entries."""

    def test_strengths_are_complementary(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning()
        emb = make_embedding_dict()
        result = apply_output_dfg_corrupt(cond, emb, strength=0.3)
        assert result[0][1]["strength"] == pytest.approx(0.3)
        assert result[1][1]["strength"] == pytest.approx(0.7)

    def test_strengths_sum_to_one(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning()
        emb = make_embedding_dict()
        for s in [0.1, 0.25, 0.5, 0.75, 0.9]:
            result = apply_output_dfg_corrupt(cond, emb, strength=s)
            total = result[0][1]["strength"] + result[1][1]["strength"]
            assert total == pytest.approx(1.0)


class TestOutputDFGCorruptEdgeCases:
    """Verify behavior at strength boundaries."""

    def test_strength_zero_returns_unchanged(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning()
        emb = make_embedding_dict()
        result = apply_output_dfg_corrupt(cond, emb, strength=0.0)
        # Should return deepcopy, not split into two entries
        assert len(result) == 1
        assert torch.allclose(result[0][0], cond[0][0])

    def test_strength_one_no_corruption(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning()
        emb = make_embedding_dict(num_tokens=4)
        result = apply_output_dfg_corrupt(cond, emb, strength=1.0)
        entry_a_tensor = result[0][0]
        # At strength=1: corrupted = 1.0*tokens + 0.0*noise, then *=1.0
        # So concept tokens should match original exactly
        concept_region = entry_a_tensor[:, -4:, :]
        expected = emb["tokens"].unsqueeze(0).expand_as(concept_region)
        assert torch.allclose(concept_region, expected, atol=1e-6)


class TestOutputDFGCorruptNoiseBehavior:
    """Verify noise corruption properties."""

    def test_seed_determinism(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning()
        emb = make_embedding_dict()
        r1 = apply_output_dfg_corrupt(cond, emb, strength=0.5, seed=42)
        r2 = apply_output_dfg_corrupt(cond, emb, strength=0.5, seed=42)
        assert torch.allclose(r1[0][0], r2[0][0])

    def test_different_seeds_different_results(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning()
        emb = make_embedding_dict()
        r1 = apply_output_dfg_corrupt(cond, emb, strength=0.5, seed=42)
        r2 = apply_output_dfg_corrupt(cond, emb, strength=0.5, seed=99)
        assert not torch.allclose(r1[0][0], r2[0][0])

    def test_magnitude_suppression_active(self, make_conditioning, make_embedding_dict):
        """At mid-strength, corrupted token norms should be less than original."""
        cond = make_conditioning()
        emb = make_embedding_dict(num_tokens=4)
        result = apply_output_dfg_corrupt(cond, emb, strength=0.5)
        entry_a_tensor = result[0][0]
        corrupted_norms = entry_a_tensor[:, -4:, :].norm(dim=-1).mean()
        original_norms = emb["tokens"].norm(dim=-1).mean()
        assert corrupted_norms < original_norms

    def test_corruption_increases_at_low_strength(self, make_conditioning, make_embedding_dict):
        """Lower strength should produce more corrupted (lower norm) concept tokens."""
        cond = make_conditioning()
        emb = make_embedding_dict(num_tokens=4)
        r_low = apply_output_dfg_corrupt(cond, emb, strength=0.2, seed=42)
        r_high = apply_output_dfg_corrupt(cond, emb, strength=0.8, seed=42)
        norm_low = r_low[0][0][:, -4:, :].norm(dim=-1).mean()
        norm_high = r_high[0][0][:, -4:, :].norm(dim=-1).mean()
        assert norm_low < norm_high


class TestOutputDFGCorruptMetadata:
    """Verify metadata preservation."""

    def test_pooled_output_preserved(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning()
        emb = make_embedding_dict()
        original_pooled = cond[0][1]["pooled_output"].clone()
        result = apply_output_dfg_corrupt(cond, emb, strength=0.5)
        assert torch.allclose(result[0][1]["pooled_output"], original_pooled)
        assert torch.allclose(result[1][1]["pooled_output"], original_pooled)

    def test_attention_mask_extended_for_entry_a(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning(seq_len=77, include_mask=True)
        emb = make_embedding_dict(num_tokens=4)
        result = apply_output_dfg_corrupt(cond, emb, strength=0.5)
        mask_a = result[0][1]["cross_attn_mask"]
        assert mask_a.shape[1] == 77 + 4

    def test_entry_b_text_is_independent_clone(self, make_conditioning, make_embedding_dict):
        """Entry B text tensor should be a clone, not a reference to Entry A."""
        cond = make_conditioning()
        emb = make_embedding_dict()
        result = apply_output_dfg_corrupt(cond, emb, strength=0.5)
        # Mutating Entry A should not affect Entry B
        result[0][0].zero_()
        assert result[1][0].norm() > 0


class TestOutputDFGCorruptDimValidation:
    """Verify dimension mismatch raises."""

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        cond = make_conditioning(hidden_dim=3584)
        emb = make_embedding_dict(hidden_dim=4096)
        with pytest.raises(ValueError, match="doesn't match"):
            apply_output_dfg_corrupt(cond, emb, strength=0.5)
