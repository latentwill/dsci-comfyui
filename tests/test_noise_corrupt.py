# tests/test_noise_corrupt.py
"""Tests for noise corruption — destroy concept direction at low strength."""

import torch
import torch.nn.functional as F
import pytest


class TestNoiseCorrupt:

    def test_strength_one_preserves_original(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=1.0, seed=42)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_strength_zero_skips_concept_tokens(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.0, seed=42)
        cond_tensor, _ = result[0]
        # Zero strength = no concept tokens appended, identical to no-embedding gen
        assert cond_tensor.shape[1] == 32, "Expected no concept tokens at strength=0"

    def test_deterministic_with_same_seed(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result1 = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)
        result2 = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)
        cond1, _ = result1[0]
        cond2, _ = result2[0]
        assert torch.allclose(cond1, cond2)

    def test_different_seeds_different_noise(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result1 = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)
        result2 = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=99)
        cond1, _ = result1[0]
        cond2, _ = result2[0]
        assert not torch.allclose(cond1, cond2)

    def test_cosine_similarity_increases_with_strength(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        sims = []
        for s in [0.05, 0.25, 0.5, 0.75, 1.0]:
            result = apply_noise_corrupt(conditioning, embedding, strength=s, seed=42)
            cond_tensor, _ = result[0]
            concept = cond_tensor[:, 32:, :].squeeze(0)
            sim = F.cosine_similarity(concept, original, dim=-1).mean().item()
            sims.append(sim)
        for i in range(len(sims) - 1):
            assert sims[i] <= sims[i + 1] + 0.05, f"Non-monotonic: {sims}"

    def test_magnitude_suppressed_at_low_strength(self, make_conditioning, make_embedding_dict):
        """Low strength tokens should have suppressed norms (invisible to softmax)."""
        original = torch.randn(4, 3584) * 3.0
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.05, seed=42)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :].squeeze(0)
        original_norms = original.norm(dim=-1)
        result_norms = concept_positions.norm(dim=-1)
        # At strength=0.05, effective=0.05^3=0.000125, norms suppressed by effective
        for i in range(4):
            assert result_norms[i] < original_norms[i] * 0.01, "Low strength norms should be heavily suppressed"

    def test_full_strength_norms_preserved(self, make_conditioning, make_embedding_dict):
        """At strength=1.0, norms should match original (effective=1, no suppression)."""
        original = torch.randn(4, 3584) * 3.0
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=1.0, seed=42)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :].squeeze(0)
        original_norms = original.norm(dim=-1)
        result_norms = concept_positions.norm(dim=-1)
        for i in range(4):
            assert torch.allclose(result_norms[i], original_norms[i], rtol=0.01)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)
        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)
        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_noise_corrupt
        with pytest.raises(ValueError, match="doesn't match"):
            apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)
