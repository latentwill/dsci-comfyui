# tests/test_noise_corrupt.py
"""Tests for apply_noise_corrupt (strength + scale for Qwen embeddings)."""

import torch
import torch.nn.functional as F
import pytest


class TestNoiseCorrupt:

    def test_strength_one_preserves_original(self, make_conditioning, make_embedding_dict):
        """At strength=1.0, noise_weight=0, so tokens = concept exactly."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=1.0, seed=42)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_strength_zero_skips_concept_tokens(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.0, seed=42)
        cond_tensor, _ = result[0]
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

    def test_different_seeds_different_output(self, make_conditioning, make_embedding_dict):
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
        # Start at 0.25 — below that, noise floor skips concept tokens entirely
        for s in [0.25, 0.5, 0.75, 1.0]:
            result = apply_noise_corrupt(conditioning, embedding, strength=s, seed=42)
            cond_tensor, _ = result[0]
            concept = cond_tensor[:, 32:, :].squeeze(0)
            sim = F.cosine_similarity(concept, original, dim=-1).mean().item()
            sims.append(sim)
        for i in range(len(sims) - 1):
            assert sims[i] <= sims[i + 1] + 0.05, f"Non-monotonic: {sims}"

    def test_noise_bump_peaks_at_midrange(self, make_conditioning, make_embedding_dict):
        """Noise contribution should be highest at strength=0.5."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        # At s=0.5, noise_weight = 4*0.5*0.5 = 1.0 (max)
        # At s=0.1, noise_weight = 4*0.1*0.9 = 0.36
        # At s=0.9, noise_weight = 4*0.9*0.1 = 0.36
        # Verify by checking different seeds produce MORE difference at 0.5 than 0.9
        r1_mid = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=42)
        r2_mid = apply_noise_corrupt(conditioning, embedding, strength=0.5, seed=99)
        diff_mid = (r1_mid[0][0] - r2_mid[0][0]).norm().item()

        r1_high = apply_noise_corrupt(conditioning, embedding, strength=0.9, seed=42)
        r2_high = apply_noise_corrupt(conditioning, embedding, strength=0.9, seed=99)
        diff_high = (r1_high[0][0] - r2_high[0][0]).norm().item()

        assert diff_mid > diff_high, "Noise influence should be stronger at midrange"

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


class TestScale:

    def test_scale_one_matches_default(self, make_conditioning, make_embedding_dict):
        """scale=1.0 should produce identical output to omitting scale."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        r_default = apply_noise_corrupt(conditioning, embedding, strength=0.75, seed=42)
        r_explicit = apply_noise_corrupt(conditioning, embedding, strength=0.75, seed=42, scale=1.0)
        assert torch.allclose(r_default[0][0], r_explicit[0][0])

    def test_scale_amplifies_concept_norms(self, make_conditioning, make_embedding_dict):
        """scale>1 should produce higher concept token norms."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        r1 = apply_noise_corrupt(conditioning, embedding, strength=0.75, seed=42, scale=1.0)
        r2 = apply_noise_corrupt(conditioning, embedding, strength=0.75, seed=42, scale=2.0)
        norm1 = r1[0][0][:, 32:, :].norm(dim=-1).mean()
        norm2 = r2[0][0][:, 32:, :].norm(dim=-1).mean()
        assert norm2 > norm1

    def test_scale_zero_zeros_concept_tokens(self, make_conditioning, make_embedding_dict):
        """scale=0 should produce zero-magnitude concept tokens."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.75, seed=42, scale=0.0)
        concept_norms = result[0][0][:, 32:, :].norm(dim=-1)
        assert torch.allclose(concept_norms, torch.zeros_like(concept_norms))

    def test_scale_does_not_affect_text_tokens(self, make_conditioning, make_embedding_dict):
        """scale should only affect concept tokens, not text."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength=0.75, seed=42, scale=3.0)
        assert torch.allclose(result[0][0][:, :32, :], original_text)

    def test_scale_proportional(self, make_conditioning, make_embedding_dict):
        """Doubling scale should roughly double concept token norms."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_noise_corrupt
        r1 = apply_noise_corrupt(conditioning, embedding, strength=0.75, seed=42, scale=1.0)
        r2 = apply_noise_corrupt(conditioning, embedding, strength=0.75, seed=42, scale=2.0)
        norm1 = r1[0][0][:, 32:, :].norm(dim=-1).mean()
        norm2 = r2[0][0][:, 32:, :].norm(dim=-1).mean()
        ratio = (norm2 / norm1).item()
        assert 1.9 < ratio < 2.1, f"Expected ratio ~2.0, got {ratio}"
