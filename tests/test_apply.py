"""Tests for apply_embedding — DSCI concept token injection into conditioning."""

import torch

from embedding import apply_embedding


class TestStrengthScaling:
    """Users control how strongly the concept influences generation via a strength slider."""

    def test_strength_zero_produces_zeros(self, make_conditioning, make_embedding_dict):
        """Strength 0.0 = no effect. Concept tokens in output are all zeros."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)

        result = apply_embedding(conditioning, embedding, strength=0.0)

        cond_tensor, _ = result[0]
        concept_tokens = cond_tensor[:, 32:, :]  # tokens after text
        assert torch.all(concept_tokens == 0.0)

    def test_strength_one_preserves_values(self, make_conditioning, make_embedding_dict):
        """Strength 1.0 = as trained. Concept tokens match original exactly."""
        original_values = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original_values)

        result = apply_embedding(conditioning, embedding, strength=1.0)

        cond_tensor, _ = result[0]
        concept_tokens = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_tokens, original_values.unsqueeze(0))

    def test_strength_scales_linearly(self, make_conditioning, make_embedding_dict):
        """Strength 0.5 = tokens at half magnitude."""
        original_values = torch.ones(4, 3584) * 2.0
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original_values)

        result = apply_embedding(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        concept_tokens = cond_tensor[:, 32:, :]
        expected = torch.ones(1, 4, 3584) * 1.0
        assert torch.allclose(concept_tokens, expected)


class TestTokenConcatenation:
    """Concept tokens are injected AFTER text tokens for trailing RoPE positions in the DiT."""

    def test_tokens_appended_after_text(self, make_conditioning, make_embedding_dict):
        """cond [1, 32, 3584] + 4 concept tokens -> output [1, 36, 3584], first 32 unchanged."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)

        result = apply_embedding(conditioning, embedding, strength=1.0)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 36, 3584)
        assert torch.allclose(cond_tensor[:, :32, :], original_text)


class TestMaskExtension:
    """Concept tokens are always active (never masked out) during DiT attention."""

    def test_mask_extended_with_ones(self, make_conditioning, make_embedding_dict):
        """If cross_attn_mask [1, 32] exists, output [1, 36] with last 4 = 1."""
        conditioning = make_conditioning(
            batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True
        )
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)

        result = apply_embedding(conditioning, embedding, strength=1.0)

        _, metadata = result[0]
        mask = metadata["cross_attn_mask"]
        assert mask.shape == (1, 36)
        assert torch.all(mask[:, 32:] == 1)

    def test_no_mask_key_passes_through(self, make_conditioning, make_embedding_dict):
        """If no mask key in metadata, dict returned without mask modification."""
        conditioning = make_conditioning(
            batch_size=1, seq_len=32, hidden_dim=3584, include_mask=False
        )
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)

        result = apply_embedding(conditioning, embedding, strength=1.0)

        _, metadata = result[0]
        assert "cross_attn_mask" not in metadata


class TestChaining:
    """Users can stack multiple concept embeddings by chaining Apply nodes.
    Order matters -- earlier tokens get lower RoPE positions."""

    def test_chain_two_embeddings(self, make_conditioning, make_embedding_dict):
        """Apply 4-token then 2-token to [1, 32, 3584] -> [1, 38, 3584]."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        emb_a = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        emb_b = make_embedding_dict(num_tokens=2, hidden_dim=3584)

        result = apply_embedding(conditioning, emb_a, strength=1.0)
        result = apply_embedding(result, emb_b, strength=1.0)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 38, 3584)

    def test_chain_preserves_earlier_concept_tokens(
        self, make_conditioning, make_embedding_dict
    ):
        """First embedding's tokens still at positions [32:36] after second apply."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        values_a = torch.ones(4, 3584) * 3.0
        emb_a = make_embedding_dict(token_values=values_a)
        emb_b = make_embedding_dict(num_tokens=2, hidden_dim=3584)

        result = apply_embedding(conditioning, emb_a, strength=1.0)
        result = apply_embedding(result, emb_b, strength=1.0)

        cond_tensor, _ = result[0]
        first_concept = cond_tensor[:, 32:36, :]
        assert torch.allclose(first_concept, torch.ones(1, 4, 3584) * 3.0)
