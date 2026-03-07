"""Integration tests — full pipeline without mocks.

Tests the complete workflow: load .emb → apply to conditioning → verify output.
"""

import torch

from embedding import apply_embedding, load_embedding


class TestEndToEndLoadAndApply:
    """
    Behavior: Complete workflow from file to modified conditioning works as a pipeline.
    """

    def test_e2e_load_and_apply(self, make_emb_file, make_conditioning):
        """
        GIVEN a valid .emb file and standard conditioning
        WHEN loading the embedding and applying it at strength 1.0
        THEN the output conditioning has the correct extended shape and values.
        """
        known_tokens = torch.ones(4, 3584) * 0.42
        emb_path = make_emb_file(name="e2e_concept", token_values=known_tokens)

        embedding = load_embedding(emb_path)
        assert embedding["method"] == "dsci"
        assert embedding["name"] == "e2e_concept"

        conditioning = make_conditioning(seq_len=77, hidden_dim=3584)
        original_text = conditioning[0][0].clone()

        result = apply_embedding(conditioning, embedding, strength=1.0)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 81, 3584)
        # Original text tokens preserved
        assert torch.allclose(cond_tensor[:, :77, :], original_text)
        # Concept tokens match known values
        assert torch.allclose(cond_tensor[:, 77:, :], known_tokens.unsqueeze(0))


class TestEndToEndStacking:
    """
    Behavior: Users can compose multiple concept embeddings in a single workflow.
    """

    def test_e2e_stacking(self, make_emb_file, make_conditioning):
        """
        GIVEN two .emb files (4 tokens and 2 tokens)
        WHEN loading both and applying sequentially
        THEN output conditioning has seq_len + 4 + 2.
        """
        emb_a_path = make_emb_file(name="style_a", num_tokens=4)
        emb_b_path = make_emb_file(name="style_b", num_tokens=2)

        embedding_a = load_embedding(emb_a_path)
        embedding_b = load_embedding(emb_b_path)

        conditioning = make_conditioning(seq_len=77, hidden_dim=3584)

        result = apply_embedding(conditioning, embedding_a, strength=1.0)
        result = apply_embedding(result, embedding_b, strength=0.5)

        cond_tensor, _ = result[0]
        assert cond_tensor.shape == (1, 83, 3584)  # 77 + 4 + 2
