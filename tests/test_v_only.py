# tests/test_v_only.py
"""Tests for V-Only strength scaling — prepare and model patch."""

import torch
import pytest


class TestPrepareVOnly:
    """prepare_v_only() stores concept metadata for the model patch to consume."""

    def test_concept_tokens_appended_at_full_strength(
        self, make_conditioning, make_embedding_dict
    ):
        """Concept tokens are always appended at full strength (patch does the scaling)."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength=0.3)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_metadata_contains_v_only_params(
        self, make_conditioning, make_embedding_dict
    ):
        """Metadata stores num_concept and v_only_strength for the model patch."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength=0.7)

        _, metadata = result[0]
        assert metadata["kinamix_num_concept"] == 4
        assert metadata["kinamix_v_only_strength"] == pytest.approx(0.7)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        """Output shape is [B, seq_len + N, D]."""
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        """Text token positions are not modified."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_mask_extended(self, make_conditioning, make_embedding_dict):
        """Attention mask extended for concept positions."""
        conditioning = make_conditioning(
            batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True
        )
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength=0.5)

        _, metadata = result[0]
        assert metadata["cross_attn_mask"].shape == (1, 36)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        """Mismatched dims raise ValueError."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import prepare_v_only
        with pytest.raises(ValueError, match="doesn't match"):
            prepare_v_only(conditioning, embedding, strength=0.5)


class TestVOnlyAttnPatch:
    """The V-Only attention patch zeros concept K and scales concept V."""

    def test_text_keys_unchanged(self):
        """Text token K vectors are not modified."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)  # 32 text + 4 concept
        v = torch.randn(1, 36, 64)
        original_k_text = k[:, :32, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(k_out[:, :32, :], original_k_text)

    def test_concept_keys_zeroed(self):
        """Concept token K vectors are set to zero (text-equivalent routing)."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(k_out[:, 32:, :], torch.zeros(1, 4, 64))

    def test_text_values_unchanged(self):
        """Text token V vectors are not modified."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_v_text = v[:, :32, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(v_out[:, :32, :], original_v_text)

    def test_concept_values_scaled(self):
        """Concept token V vectors are scaled by strength."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.3)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_v_concept = v[:, 32:, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        expected = original_v_concept * 0.3
        assert torch.allclose(v_out[:, 32:, :], expected)

    def test_strength_zero_zeros_concept_values(self):
        """strength=0 → concept V = 0 (no concept contribution)."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.0)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(v_out[:, 32:, :], torch.zeros(1, 4, 64))

    def test_strength_one_preserves_concept_values(self):
        """strength=1 → concept V unchanged (full contribution)."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=1.0)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_v_concept = v[:, 32:, :].clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(v_out[:, 32:, :], original_v_concept)

    def test_query_unchanged(self):
        """Q is never modified."""
        from scaling import make_v_only_attn_patch
        patch_fn = make_v_only_attn_patch(num_concept=4, strength=0.5)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_q = q.clone()

        q_out, k_out, v_out = patch_fn(q, k, v, {})

        assert torch.allclose(q_out, original_q)
