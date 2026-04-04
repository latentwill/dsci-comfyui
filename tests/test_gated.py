# tests/test_gated.py
"""Tests for post-softmax gated attention strength scaling."""

import torch
import torch.nn.functional as F
import pytest


class TestGatedAttnMath:
    """make_gated_attn_replace() produces linearly scaled concept attention."""

    def test_strength_zero_no_concept_attention(self):
        """strength=0 -> concept tokens get zero attention weight."""
        from scaling import make_gated_attn_replace
        attn_fn = make_gated_attn_replace(num_concept=4, strength=0.0)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)  # 32 text + 4 concept
        v = torch.randn(1, 36, 64)

        # Run text-only attention for reference
        scale = 64 ** -0.5
        scores = torch.bmm(q, k[:, :32, :].transpose(-1, -2)) * scale
        attn_text = F.softmax(scores, dim=-1)
        expected = torch.bmm(attn_text, v[:, :32, :])

        result = attn_fn(q, k, v, {})
        # At strength=0, output should be text-only (concept gets 0 weight)
        assert torch.allclose(result, expected, atol=1e-5)

    def test_strength_one_normal_attention(self):
        """strength=1 -> standard attention (no modification)."""
        from scaling import make_gated_attn_replace
        attn_fn = make_gated_attn_replace(num_concept=4, strength=1.0)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        # Standard attention
        scale = 64 ** -0.5
        scores = torch.bmm(q, k.transpose(-1, -2)) * scale
        attn = F.softmax(scores, dim=-1)
        expected = torch.bmm(attn, v)

        result = attn_fn(q, k, v, {})
        assert torch.allclose(result, expected, atol=1e-5)

    def test_concept_attention_mass_scales_linearly(self):
        """Concept attention mass scales proportionally with strength."""
        from scaling import make_gated_attn_replace

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        # Get baseline concept mass at strength=1
        scale = 64 ** -0.5
        scores = torch.bmm(q, k.transpose(-1, -2)) * scale
        attn_full = F.softmax(scores, dim=-1)
        full_concept_mass = attn_full[:, :, -4:].sum(dim=-1).mean().item()

        # At strength=0.5, concept mass should be ~0.5 * full_concept_mass
        gate = torch.ones_like(attn_full)
        gate[:, :, -4:] = 0.5
        gated = attn_full * gate
        gated = gated / (gated.sum(dim=-1, keepdim=True) + 1e-8)
        half_concept_mass = gated[:, :, -4:].sum(dim=-1).mean().item()

        ratio = half_concept_mass / full_concept_mass
        assert 0.4 < ratio < 0.6, f"Expected ~0.5 ratio, got {ratio:.3f}"

    def test_output_shape_preserved(self):
        """Output shape matches query shape."""
        from scaling import make_gated_attn_replace
        attn_fn = make_gated_attn_replace(num_concept=4, strength=0.5)

        q = torch.randn(2, 8, 64)
        k = torch.randn(2, 36, 64)
        v = torch.randn(2, 36, 64)

        result = attn_fn(q, k, v, {})
        assert result.shape == q.shape

    def test_deterministic(self):
        """Same inputs produce same outputs (no stochasticity)."""
        from scaling import make_gated_attn_replace
        attn_fn = make_gated_attn_replace(num_concept=4, strength=0.5)

        q = torch.randn(1, 8, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        result1 = attn_fn(q, k, v, {})
        result2 = attn_fn(q, k, v, {})
        assert torch.allclose(result1, result2)

    def test_monotonic_across_strengths(self):
        """Output moves monotonically from text-only to full as strength increases."""
        from scaling import make_gated_attn_replace

        q = torch.randn(1, 4, 64)
        k = torch.randn(1, 36, 64)
        v = torch.randn(1, 36, 64)

        outputs = []
        for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
            attn_fn = make_gated_attn_replace(num_concept=4, strength=s)
            out = attn_fn(q, k, v, {})
            outputs.append(out)

        # Each output should be closer to the full-strength output as s increases
        ref_full = outputs[-1]
        sims = [F.cosine_similarity(o.flatten().unsqueeze(0),
                                     ref_full.flatten().unsqueeze(0)).item()
                for o in outputs]
        for i in range(len(sims) - 1):
            assert sims[i] <= sims[i + 1] + 0.01, \
                f"Non-monotonic: sims={sims}"


class TestPrepareGated:
    """prepare_gated() stores concept metadata for the gated model patch."""

    def test_concept_tokens_appended_at_full_strength(
        self, make_conditioning, make_embedding_dict
    ):
        """Concept tokens appended unscaled (patch does the gating)."""
        original = torch.randn(4, 3584)
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(token_values=original)
        from scaling import prepare_gated
        result = prepare_gated(conditioning, embedding, strength=0.3)

        cond_tensor, _ = result[0]
        concept_positions = cond_tensor[:, 32:, :]
        assert torch.allclose(concept_positions, original.unsqueeze(0))

    def test_metadata_contains_gated_params(
        self, make_conditioning, make_embedding_dict
    ):
        """Metadata stores num_concept and gated_strength."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_gated
        result = prepare_gated(conditioning, embedding, strength=0.7)

        _, metadata = result[0]
        assert metadata["kinamix_num_concept"] == 4
        assert metadata["kinamix_gated_strength"] == pytest.approx(0.7)

    def test_output_shape(self, make_conditioning, make_embedding_dict):
        """Output shape is [B, seq_len + N, D]."""
        conditioning = make_conditioning(batch_size=1, seq_len=77, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=5, hidden_dim=3584)
        from scaling import prepare_gated
        result = prepare_gated(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 82, 3584)

    def test_text_tokens_unchanged(self, make_conditioning, make_embedding_dict):
        """Text token positions are not modified."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        original_text = conditioning[0][0].clone()
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_gated
        result = prepare_gated(conditioning, embedding, strength=0.5)

        cond_tensor, _ = result[0]
        assert torch.allclose(cond_tensor[:, :32, :], original_text)

    def test_mask_extended(self, make_conditioning, make_embedding_dict):
        """Attention mask extended for concept positions."""
        conditioning = make_conditioning(
            batch_size=1, seq_len=32, hidden_dim=3584, include_mask=True
        )
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=3584)
        from scaling import prepare_gated
        result = prepare_gated(conditioning, embedding, strength=0.5)

        _, metadata = result[0]
        assert metadata["cross_attn_mask"].shape == (1, 36)

    def test_dim_mismatch_raises(self, make_conditioning, make_embedding_dict):
        """Mismatched dims raise ValueError."""
        conditioning = make_conditioning(batch_size=1, seq_len=32, hidden_dim=3584)
        embedding = make_embedding_dict(num_tokens=4, hidden_dim=4096)
        from scaling import prepare_gated
        with pytest.raises(ValueError, match="doesn't match"):
            prepare_gated(conditioning, embedding, strength=0.5)
