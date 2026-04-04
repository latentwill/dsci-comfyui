# tests/test_corridor_kv.py
"""Tests for Corridor-Gated KV — per-token gating based on cosine distance."""

import torch
import pytest


class TestCorridorKVPrep:

    def test_concept_tokens_appended(self, make_conditioning, make_embedding_dict):
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.5)
        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_metadata_has_gates(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.5)
        _, metadata = result[0]
        assert "kinamix_corridor_gates" in metadata
        assert metadata["kinamix_corridor_gates"].shape == (1, 4)

    def test_metadata_has_num_concept(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.5)
        _, metadata = result[0]
        assert metadata["kinamix_num_concept"] == 4

    @pytest.mark.parametrize("s", [0.1, 0.3, 0.5, 0.8, 1.0])
    def test_gates_bounded_zero_to_strength(self, make_conditioning, make_embedding_dict, s):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=s)
        _, metadata = result[0]
        gates = metadata["kinamix_corridor_gates"]
        assert gates.min() >= -0.01
        assert gates.max() <= s + 0.01

    def test_strength_zero_gates_near_zero(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.0)
        _, metadata = result[0]
        gates = metadata["kinamix_corridor_gates"]
        assert (gates < 0.01).all()

    def test_strength_one_all_gates_high(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=1.0)
        _, metadata = result[0]
        gates = metadata["kinamix_corridor_gates"]
        assert (gates > 0.5).all()

    def test_distinctive_tokens_gated_higher(self):
        from scaling import prepare_corridor_kv
        torch.manual_seed(42)
        text_direction = torch.randn(1, 3584)
        text_direction = text_direction / text_direction.norm()
        token_close = text_direction.squeeze(0) * 3.0 + torch.randn(3584) * 0.1
        token_far = torch.randn(3584) * 3.0
        tokens = torch.stack([token_close, torch.randn(3584), torch.randn(3584), token_far])
        text_cond = text_direction.expand(1, 32, 3584) * 3.0 + torch.randn(1, 32, 3584) * 0.3
        conditioning = [(text_cond, {"pooled_output": torch.randn(1, 3584)})]
        embedding = {
            "tokens": tokens, "method": "dsci", "name": "test",
            "encoder": None, "hidden_dim": 3584, "num_tokens": 4,
        }
        result = prepare_corridor_kv(conditioning, embedding, strength=0.5)
        _, metadata = result[0]
        gates = metadata["kinamix_corridor_gates"]
        # token_far (index 3) should have higher gate than token_close (index 0)
        assert gates[0, 3] > gates[0, 0]

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import prepare_corridor_kv
        result = prepare_corridor_kv(conditioning, embedding, strength=0.5)
        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import prepare_corridor_kv
        with pytest.raises(ValueError, match="doesn't match"):
            prepare_corridor_kv(conditioning, embedding, strength=0.5)


class TestCorridorKVPatch:

    def test_text_unchanged_3d(self):
        from scaling import make_corridor_kv_attn1_patch
        gates = torch.tensor([[0.2, 0.5, 0.8, 1.0]])
        patch_fn = make_corridor_kv_attn1_patch(num_concept=4, gates=gates)
        q = torch.randn(1, 40, 64)
        k = torch.randn(1, 40, 64)
        v = torch.randn(1, 40, 64)
        original_k_text = k[:, :-4, :].clone()
        original_v_text = v[:, :-4, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, :-4, :], original_k_text)
        assert torch.allclose(v_out[:, :-4, :], original_v_text)

    def test_per_token_scaling_3d(self):
        from scaling import make_corridor_kv_attn1_patch
        gates = torch.tensor([[0.2, 0.5, 0.8, 1.0]])
        patch_fn = make_corridor_kv_attn1_patch(num_concept=4, gates=gates)
        q = torch.randn(1, 40, 64)
        k = torch.randn(1, 40, 64)
        v = torch.randn(1, 40, 64)
        original_k_concept = k[:, -4:, :].clone()
        original_v_concept = v[:, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        g = gates.view(1, 4, 1)
        assert torch.allclose(k_out[:, -4:, :], original_k_concept * g)
        assert torch.allclose(v_out[:, -4:, :], original_v_concept * g)

    def test_4d_tensor_handling(self):
        from scaling import make_corridor_kv_attn1_patch
        gates = torch.tensor([[0.3, 0.7, 0.9, 1.0]])
        patch_fn = make_corridor_kv_attn1_patch(num_concept=4, gates=gates)
        q = torch.randn(1, 28, 40, 64)
        k = torch.randn(1, 28, 40, 64)
        v = torch.randn(1, 28, 40, 64)
        original_k_text = k[:, :, :-4, :].clone()
        original_v_text = v[:, :, :-4, :].clone()
        original_k_concept = k[:, :, -4:, :].clone()
        original_v_concept = v[:, :, -4:, :].clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        g = gates.view(1, 1, 4, 1)
        assert torch.allclose(k_out[:, :, -4:, :], original_k_concept * g)
        assert torch.allclose(v_out[:, :, -4:, :], original_v_concept * g)
        assert torch.allclose(k_out[:, :, :-4, :], original_k_text)
        assert torch.allclose(v_out[:, :, :-4, :], original_v_text)

    def test_zero_gates_zero_output(self):
        from scaling import make_corridor_kv_attn1_patch
        gates = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
        patch_fn = make_corridor_kv_attn1_patch(num_concept=4, gates=gates)
        q = torch.randn(1, 40, 64)
        k = torch.randn(1, 40, 64)
        v = torch.randn(1, 40, 64)
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(k_out[:, -4:, :], torch.zeros(1, 4, 64))
        assert torch.allclose(v_out[:, -4:, :], torch.zeros(1, 4, 64))

    def test_query_unchanged(self):
        from scaling import make_corridor_kv_attn1_patch
        gates = torch.tensor([[0.2, 0.5, 0.8, 1.0]])
        patch_fn = make_corridor_kv_attn1_patch(num_concept=4, gates=gates)
        q = torch.randn(1, 40, 64)
        k = torch.randn(1, 40, 64)
        v = torch.randn(1, 40, 64)
        original_q = q.clone()
        q_out, k_out, v_out = patch_fn(q, k, v, {})
        assert torch.allclose(q_out, original_q)
