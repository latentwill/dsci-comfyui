# tests/test_gated_attn1.py
"""Tests for gated attention on attn1 — MMDiT compatible."""

import torch
import pytest


class TestPrepareGatedAttn1:

    def test_concept_tokens_appended(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import prepare_gated_attn1
        result = prepare_gated_attn1(conditioning, embedding, strength=0.3)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_metadata_stored(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_gated_attn1
        result = prepare_gated_attn1(conditioning, embedding, strength=0.7)
        _, metadata = result[0]
        assert metadata["kinamix_num_concept"] == 4
        assert metadata["kinamix_gated_attn1_strength"] == pytest.approx(0.7)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import prepare_gated_attn1
        result = prepare_gated_attn1(conditioning, embedding, strength=0.5)
        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import prepare_gated_attn1
        with pytest.raises(ValueError, match="doesn't match"):
            prepare_gated_attn1(conditioning, embedding, strength=0.5)


class TestGatedAttn1Patch:

    def test_text_keys_unchanged_3d(self):
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.5)
        q = torch.randn(1, 40, 64)
        k = torch.randn(1, 40, 64)
        v = torch.randn(1, 40, 64)
        original_k_text = k[:, :-4, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, :-4, :], original_k_text)

    def test_concept_keys_scaled_3d(self):
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.3)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_k_concept = k[:, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        expected = original_k_concept * 0.3
        assert torch.allclose(k_out[:, -4:, :], expected)

    def test_strength_zero_zeros_concept_keys(self):
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.0)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, -4:, :], torch.zeros(1, 4, 64))

    def test_strength_one_preserves_keys(self):
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=1.0)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_k = k[:, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, -4:, :], original_k)

    def test_values_unchanged(self):
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.5)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_v = v.clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(v_out, original_v)

    def test_4d_tensor_handling(self):
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.5)
        q = torch.randn(1, 28, 40, 64)
        k = torch.randn(1, 28, 40, 64)
        v = torch.randn(1, 28, 40, 64)
        original_k_concept = k[:, :, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        expected = original_k_concept * 0.5
        assert torch.allclose(k_out[:, :, -4:, :], expected)
        assert torch.allclose(k_out[:, :, :-4, :], k[:, :, :-4, :])

    def test_query_unchanged(self):
        from scaling import make_gated_attn1_patch
        patch_fn = make_gated_attn1_patch(num_concept=4, strength=0.5)
        q = torch.randn(1, 36, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)
        original_q = q.clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(q_out, original_q)
