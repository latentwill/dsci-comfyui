# tests/test_noise_corrupt.py
"""Tests for text-mean interpolation — smooth concept strength control."""

import torch
import torch.nn.functional as F
import pytest


class TestNoiseCorrupt:

    def test_strength_one_preserves_original(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=1.0)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_strength_zero_skips_concept_tokens(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.0)
        cond_tensor, _ = result[0]
        assert cond_tensor.shape[1] == 32, "Expected no concept tokens at strength=0"

    def test_deterministic(self, make_conditioning, make_embedding_dict):
        """Same inputs produce same outputs (no random noise involved)."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result1 = apply_noise_corrupt(conditioning, embedding, strength=0.5)
        result2 = apply_noise_corrupt(conditioning, embedding, strength=0.5)
        cond1, _ = result1[0]
        cond2, _ = result2[0]
        assert torch.allclose(cond1, cond2)

    def test_cosine_similarity_increases_with_strength(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        sims = []
        for s in [0.1, 0.25, 0.5, 0.75, 1.0]:
            result = apply_noise_corrupt(conditioning, embedding, strength=s)
            cond_tensor, _ = result[0]
            concept = cond_tensor[:, 32:, :].squeeze(0)
            sim = F.cosine_similarity(concept, original, dim=-1).mean().item()
            sims.append(sim)
        for i in range(len(sims) - 1):
            assert sims[i] <= sims[i + 1] + 0.05, f"Non-monotonic: {sims}"

    def test_low_strength_near_text_mean(self, make_conditioning, make_embedding_dict):
        """At low strength, concept tokens should be close to text mean direction."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        text_mean = conditioning[0][0].mean(dim=1, keepdim=True)  # [1, 1, D]
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.05)
        cond_tensor, _ = result[0]
        concept = cond_tensor[:, 32:, :]  # [1, 4, D]
        # Each concept token should be very close to text_mean direction
        sim = F.cosine_similarity(concept, text_mean, dim=-1).mean().item()
        assert sim > 0.95, f"Low-strength tokens should be near text-mean, got cosine sim {sim}"

    def test_full_strength_norms_preserved(self, make_conditioning, make_embedding_dict):
        """At strength=1.0, norms should match original."""
        original = torch.randn(4, 3584) * 3.0
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=1.0)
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
        result = apply_noise_corrupt(conditioning, embedding, strength=0.5)
        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.5)
        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_noise_corrupt
        with pytest.raises(ValueError, match="doesn't match"):
            apply_noise_corrupt(conditioning, embedding, strength=0.5)
