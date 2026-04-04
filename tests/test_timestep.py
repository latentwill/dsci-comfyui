# tests/test_timestep.py
"""Tests for timestep scheduling — concept tokens active for a portion of denoising."""

import torch
import pytest


class TestTimestepSchedule:

    def test_mid_range_returns_three_entries(self, make_conditioning, make_embedding_dict):
        """Window in middle → concept entry + before text-only + after text-only."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.3, end_percent=0.7)
        assert len(result) == 3

    def test_start_at_zero_returns_two_entries(self, make_conditioning, make_embedding_dict):
        """Window starting at 0 → concept entry + after text-only (no before needed)."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)
        assert len(result) == 2

    def test_end_at_one_returns_two_entries(self, make_conditioning, make_embedding_dict):
        """Window ending at 1.0 → concept entry + before text-only (no after needed)."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.5, end_percent=1.0)
        assert len(result) == 2

    def test_full_range_returns_one_entry(self, make_conditioning, make_embedding_dict):
        """start=0.0 end=1.0 → only concept entry, no text-only needed."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=1.0)
        assert len(result) == 1

    def test_concept_entry_has_tokens(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)
        cond_tensor, meta = result[0]
        assert cond_tensor.shape == (1, 36, 3584)
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))
        assert meta["start_percent"] == pytest.approx(0.0)
        assert meta["end_percent"] == pytest.approx(0.5)

    def test_text_only_entries_have_no_concept(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.3, end_percent=0.7)
        # Entries 1 and 2 are text-only (no concept tokens appended)
        for entry in result[1:]:
            cond_tensor, _ = entry
            assert cond_tensor.shape[1] == 32, "Text-only entries should not have concept tokens"

    def test_text_only_entries_cover_remaining_range(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.3, end_percent=0.7)
        _, before_meta = result[1]
        _, after_meta = result[2]
        assert before_meta["start_percent"] == pytest.approx(0.0)
        assert before_meta["end_percent"] == pytest.approx(0.3)
        assert after_meta["start_percent"] == pytest.approx(0.7)
        assert after_meta["end_percent"] == pytest.approx(1.0)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)
        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_mask_extended_on_concept_entry(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)
        _, metadata = result[0]
        assert metadata["cross_attn_mask"].shape == (1, 36)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_timestep_schedule
        with pytest.raises(ValueError, match="doesn't match"):
            apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)
