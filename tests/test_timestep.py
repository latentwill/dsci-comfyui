# tests/test_timestep.py
"""Tests for timestep scheduling — concept tokens active for a portion of denoising."""

import torch
import pytest


class TestTimestepSchedule:

    def test_concept_tokens_appended(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_start_percent_stored(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.2, end_percent=0.8)
        _, metadata = result[0]
        assert metadata["start_percent"] == pytest.approx(0.2)

    def test_end_percent_stored(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.3)
        _, metadata = result[0]
        assert metadata["end_percent"] == pytest.approx(0.3)

    def test_full_range_no_restriction(self, make_conditioning, make_embedding_dict):
        """start=0.0 end=1.0 means concept active for entire denoising."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=1.0)
        _, metadata = result[0]
        assert metadata["start_percent"] == pytest.approx(0.0)
        assert metadata["end_percent"] == pytest.approx(1.0)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)
        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_timestep_schedule
        result = apply_timestep_schedule(conditioning, embedding, start_percent=0.0, end_percent=0.5)
        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_mask_extended(self, make_conditioning, make_embedding_dict):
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
