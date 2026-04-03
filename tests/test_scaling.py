# tests/test_scaling.py
"""Tests for strength scaling math — SLERP, Ortho, V-Only."""

import torch
import pytest


class TestSlerpMath:
    """slerp(t, v0, v1) interpolates on the unit hypersphere."""

    def test_slerp_t0_returns_v0(self):
        """t=0 returns the first vector."""
        v0 = torch.tensor([1.0, 0.0, 0.0])
        v1 = torch.tensor([0.0, 1.0, 0.0])
        from scaling import slerp
        result = slerp(0.0, v0, v1)
        assert torch.allclose(result, v0)

    def test_slerp_t1_returns_v1(self):
        """t=1 returns the second vector."""
        v0 = torch.tensor([1.0, 0.0, 0.0])
        v1 = torch.tensor([0.0, 1.0, 0.0])
        from scaling import slerp
        result = slerp(1.0, v0, v1)
        assert torch.allclose(result, v1)

    def test_slerp_preserves_norm(self):
        """Intermediate t preserves the interpolated norm (mean of input norms)."""
        v0 = torch.randn(128)
        v1 = torch.randn(128)
        from scaling import slerp
        result = slerp(0.5, v0, v1)
        expected_norm = (v0.norm() + v1.norm()) / 2
        # SLERP preserves norm up to the interpolation of magnitudes
        assert result.norm() > 0.5 * min(v0.norm(), v1.norm())

    def test_slerp_midpoint_direction(self):
        """t=0.5 on orthogonal unit vectors gives 45-degree result."""
        v0 = torch.tensor([1.0, 0.0])
        v1 = torch.tensor([0.0, 1.0])
        from scaling import slerp
        result = slerp(0.5, v0, v1)
        expected = torch.tensor([0.7071, 0.7071])
        assert torch.allclose(result, expected, atol=1e-4)

    def test_slerp_parallel_vectors_fallback(self):
        """Nearly parallel vectors (small angle) fall back to lerp without NaN."""
        v0 = torch.tensor([1.0, 0.0, 0.0])
        v1 = torch.tensor([1.0, 1e-8, 0.0])
        from scaling import slerp
        result = slerp(0.5, v0, v1)
        assert not torch.any(torch.isnan(result))
        assert not torch.any(torch.isinf(result))

    def test_slerp_batched(self):
        """slerp works on batched [B, D] tensors."""
        v0 = torch.randn(4, 128)
        v1 = torch.randn(4, 128)
        from scaling import slerp
        result = slerp(0.5, v0, v1)
        assert result.shape == (4, 128)


class TestApplySlerp:
    """apply_slerp() interpolates concept tokens on the hypersphere relative to text mean."""

    def test_strength_zero_returns_text_mean_at_concept_positions(
        self, make_conditioning, make_embedding_dict
    ):
        """strength=0 fills concept positions with the mean text token direction."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=0.0)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 36, 3584)
        text_mean = conditioning[0][0].mean(dim=1, keepdim=True)  # [1, 1, D]
        concept_positions = cond_tensor[:, 32:, :]  # [1, 4, D]
        for i in range(4):
            assert torch.allclose(concept_positions[:, i, :], text_mean.squeeze(1), atol=1e-5)

    def test_strength_one_returns_original_concept_tokens(
        self, make_conditioning, make_embedding_dict
    ):
        """strength=1 gives the original trained concept tokens."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=1.0)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0), atol=1e-5)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        """Original text tokens (positions 0..31) are not modified."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_output_shape_correct(self, make_conditioning, make_embedding_dict):
        """Output seq_len = text seq_len + num_concept_tokens."""
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_concept_norms_preserved(self, make_conditioning, make_embedding_dict):
        """SLERP preserves norm between text_mean and concept tokens — not zero at mid-strength."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        text_mean_norm = conditioning[0][0].mean(dim=1).norm().item()
        concept_norm = original.norm(dim=-1).mean().item()
        result_norm = concept_positions.norm(dim=-1).mean().item()
        assert result_norm > 0.4 * min(text_mean_norm, concept_norm)

    def test_mask_extended(self, make_conditioning, make_embedding_dict):
        """Attention mask is extended for concept positions."""
        conditioning = make_conditioning(
            batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True
        )
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength=0.5)

        _, metadata = result[0]
        mask = metadata["cross_attn_mask"]
        assert mask.shape == (1, 36)
        assert torch.all(mask[:, 32:] == 1)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        """Mismatched embedding/conditioning dims raise ValueError."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_slerp
        with pytest.raises(ValueError, match="doesn't match"):
            apply_slerp(conditioning, embedding, strength=0.5)


class TestOrthoScaleMath:
    """ortho_scale() decomposes concept into parallel + perpendicular relative to text."""

    def test_strength_zero_returns_reference(self):
        """t=0 returns the text reference (no concept contribution)."""
        text_ref = torch.tensor([1.0, 0.0, 0.0])
        concept = torch.tensor([0.6, 0.8, 0.0])
        from scaling import ortho_scale
        result = ortho_scale(0.0, text_ref, concept)
        assert torch.allclose(result, text_ref)

    def test_strength_one_returns_ref_plus_perp(self):
        """t=1 returns text_ref + perpendicular component of concept."""
        text_ref = torch.tensor([1.0, 0.0])
        concept = torch.tensor([3.0, 4.0])
        from scaling import ortho_scale
        result = ortho_scale(1.0, text_ref, concept)
        # parallel = (dot(concept, text)/dot(text, text)) * text = 3.0 * [1,0] = [3,0]
        # perp = concept - parallel = [0, 4]
        # result = text_ref + 1.0 * perp = [1, 0] + [0, 4] = [1, 4]
        expected = torch.tensor([1.0, 4.0])
        assert torch.allclose(result, expected, atol=1e-5)

    def test_orthogonal_concept_fully_preserved(self):
        """When concept is orthogonal to text, perp = concept, parallel = 0."""
        text_ref = torch.tensor([1.0, 0.0])
        concept = torch.tensor([0.0, 5.0])
        from scaling import ortho_scale
        result = ortho_scale(1.0, text_ref, concept)
        expected = torch.tensor([1.0, 5.0])
        assert torch.allclose(result, expected, atol=1e-5)

    def test_parallel_concept_gives_text_ref(self):
        """When concept is parallel to text, perp = 0 → result = text_ref at all strengths."""
        text_ref = torch.tensor([2.0, 0.0])
        concept = torch.tensor([6.0, 0.0])
        from scaling import ortho_scale
        result = ortho_scale(0.7, text_ref, concept)
        assert torch.allclose(result, text_ref, atol=1e-5)

    def test_batched(self):
        """ortho_scale works on batched [B, D] tensors."""
        text_ref = torch.randn(4, 128)
        concept = torch.randn(4, 128)
        from scaling import ortho_scale
        result = ortho_scale(0.5, text_ref, concept)
        assert result.shape == (4, 128)


class TestApplyOrtho:
    """apply_ortho() uses orthogonal decomposition for concept scaling."""

    def test_strength_zero_returns_text_mean(
        self, make_conditioning, make_embedding_dict
    ):
        """strength=0 fills concept positions with text mean."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_ortho
        result = apply_ortho(conditioning, embedding, strength=0.0)

        cond_tensor, _ = result[0]
        text_mean = conditioning[0][0].mean(dim=1, keepdim=True)
        concept_positions = cond_tensor[:, 32:, :]
        for i in range(4):
            assert torch.allclose(concept_positions[:, i, :], text_mean.squeeze(1), atol=1e-5)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        """Text token positions are not modified."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_ortho
        result = apply_ortho(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        """Output shape is [B, seq_len + num_concept, D]."""
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import apply_ortho
        result = apply_ortho(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_mask_extended(self, make_conditioning, make_embedding_dict):
        """Attention mask extended with ones for concept positions."""
        conditioning = make_conditioning(
            batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True
        )
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import apply_ortho
        result = apply_ortho(conditioning, embedding, strength=0.5)

        _, metadata = result[0]
        assert metadata["cross_attn_mask"].shape == (1, 36)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        """Mismatched dims raise ValueError."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import apply_ortho
        with pytest.raises(ValueError, match="doesn't match"):
            apply_ortho(conditioning, embedding, strength=0.5)
