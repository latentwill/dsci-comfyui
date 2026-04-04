# tests/test_timestep.py
"""Tests for timestep scheduling — concept in final portion of denoising."""

import torch
import pytest


class TestTimestepSchedule:

    def test_zero_strength_returns_text_only(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, strength=0.0)
        assert len(result) == 1
        cond_tensor, _ = result[0]
        assert cond_tensor.shape[1] == 32, "Zero strength should not append concept tokens"

    def test_full_strength_returns_one_entry(self, make_conditioning, make_embedding_dict):
        """strength=1.0 → concept for entire denoise, no text-only entry needed."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, strength=1.0)
        assert len(result) == 1
        cond_tensor, meta = result[0]
        assert cond_tensor.shape == (1, 36, 3584)
        assert meta["start_percent"] == pytest.approx(0.0)
        assert meta["end_percent"] == pytest.approx(1.0)

    def test_partial_strength_returns_two_entries(self, make_conditioning, make_embedding_dict):
        """Partial strength → concept entry + text-only before entry."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, strength=0.5)
        assert len(result) == 2

    def test_concept_entry_covers_final_portion(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, strength=0.25)
        concept_cond, concept_meta = result[0]
        assert concept_meta["start_percent"] == pytest.approx(0.75)
        assert concept_meta["end_percent"] == pytest.approx(1.0)
        assert concept_cond.shape[1] == 36  # text + concept tokens

    def test_text_only_entry_covers_early_portion(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, strength=0.25)
        text_cond, text_meta = result[1]
        assert text_meta["start_percent"] == pytest.approx(0.0)
        assert text_meta["end_percent"] == pytest.approx(0.75)
        assert text_cond.shape[1] == 32  # text only, no concept tokens

    def test_concept_tokens_match_embedding(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, strength=0.5)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, strength=0.5)
        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_mask_extended_on_concept_entry(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, strength=0.5)
        _, metadata = result[0]
        assert metadata["cross_attn_mask"].shape == (1, 36)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_timestep_schedule
        with pytest.raises(ValueError, match="doesn't match"):
            apply_timestep_schedule(conditioning, embedding, strength=0.5)
