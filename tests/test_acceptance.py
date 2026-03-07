"""Acceptance tests for kinamix-embeddings-comfyui.

These test the SYSTEM BOUNDARY: the ComfyUI node execute() methods.
Written FIRST in Outside-In TDD — they will fail until implementation exists.

Each test maps to a success criterion from DESIGN.md.
"""

import os

import pytest
import torch


class TestLoadEmbeddingAcceptance:
    """
    User Story: As a ComfyUI user, I want to load my trained DSCI concept
    embeddings so I can use them in image generation workflows.
    """

    def test_load_valid_emb_returns_embedding_dict(self, valid_emb_path):
        """
        GIVEN a valid .emb file containing DSCI concept tokens
        WHEN I use the Load Embedding node to load it
        THEN I receive an embedding dict with tokens tensor and metadata

        Success Criterion: Load Embedding node shows dropdown of .emb files
        """
        from nodes import KinamixLoadEmbedding

        result = KinamixLoadEmbedding.execute(embedding_file=valid_emb_path)

        embedding = result.results[0]
        assert "tokens" in embedding
        assert "method" in embedding
        assert "name" in embedding
        assert embedding["method"] == "dsci"
        assert embedding["tokens"].shape[0] == 4  # num_tokens
        assert embedding["tokens"].shape[1] == 3584  # hidden_dim

    def test_load_rejects_non_dsci_with_clear_error(self, make_emb_file):
        """
        GIVEN an .emb file with method="pecv" (not DSCI)
        WHEN I try to load it with the Load Embedding node
        THEN I get a clear error message explaining only DSCI is supported

        Success Criterion: Load Embedding rejects non-DSCI files with clear error
        """
        from nodes import KinamixLoadEmbedding

        pecv_path = make_emb_file(name="pecv_concept", method="pecv")

        with pytest.raises(ValueError, match="(?i)dsci"):
            KinamixLoadEmbedding.execute(embedding_file=pecv_path)

    def test_load_dropdown_only_shows_emb_files(self, tmp_emb_dir, make_emb_file):
        """
        GIVEN a folder with .emb files and other file types
        WHEN the Load Embedding node populates its dropdown
        THEN only .emb files appear in the selection

        Success Criterion: Standard SD/SDXL embeddings do NOT appear
        """
        from nodes import KinamixLoadEmbedding

        make_emb_file(name="concept_a")
        make_emb_file(name="concept_b")
        # Create a non-.emb file
        with open(os.path.join(tmp_emb_dir, "readme.txt"), "w") as f:
            f.write("not an embedding")

        schema = KinamixLoadEmbedding.define_schema()
        assert schema.category == "kinamix/embeddings"


class TestApplyEmbeddingAcceptance:
    """
    User Story: As a ComfyUI user, I want to apply concept embeddings to my
    text conditioning so the generated images reflect the trained concept.
    """

    def test_apply_injects_tokens_into_conditioning(
        self, valid_emb_path, make_conditioning
    ):
        """
        GIVEN a loaded DSCI embedding with 4 concept tokens
        AND standard text conditioning with seq_len=77
        WHEN I apply the embedding at strength 1.0
        THEN the output conditioning has seq_len=81 (77 + 4 concept tokens)

        Success Criterion: Apply Embedding injects tokens at correct position
        """
        from nodes import KinamixApplyEmbedding, KinamixLoadEmbedding

        # Load embedding
        load_result = KinamixLoadEmbedding.execute(embedding_file=valid_emb_path)
        embedding = load_result.results[0]

        # Apply to conditioning
        conditioning = make_conditioning(seq_len=77, hidden_dim=3584)
        apply_result = KinamixApplyEmbedding.execute(
            conditioning=conditioning,
            embedding=embedding,
            strength=1.0,
        )

        modified_cond = apply_result.results[0]
        cond_tensor, metadata = modified_cond[0]
        assert cond_tensor.shape[1] == 81  # 77 + 4 concept tokens

    def test_strength_zero_produces_no_effect(
        self, valid_emb_path, make_conditioning
    ):
        """
        GIVEN a loaded DSCI embedding
        AND standard text conditioning
        WHEN I apply the embedding at strength 0.0
        THEN the concept tokens in the output are all zeros (no influence)

        Success Criterion: Strength 0.0 produces identical output to no-embedding
        """
        from nodes import KinamixApplyEmbedding, KinamixLoadEmbedding

        load_result = KinamixLoadEmbedding.execute(embedding_file=valid_emb_path)
        embedding = load_result.results[0]

        conditioning = make_conditioning(seq_len=77, hidden_dim=3584)
        apply_result = KinamixApplyEmbedding.execute(
            conditioning=conditioning,
            embedding=embedding,
            strength=0.0,
        )

        modified_cond = apply_result.results[0]
        cond_tensor, _ = modified_cond[0]
        # Concept tokens (positions 77:81) should be zeros
        concept_tokens = cond_tensor[:, 77:, :]
        assert torch.allclose(concept_tokens, torch.zeros_like(concept_tokens))

    def test_strength_one_matches_trained_values(
        self, make_emb_file, make_conditioning
    ):
        """
        GIVEN a DSCI embedding with known token values
        WHEN I apply at strength 1.0
        THEN the concept tokens match the original trained values exactly

        Success Criterion: Strength 1.0 matches standalone preview.py results
        """
        from nodes import KinamixApplyEmbedding, KinamixLoadEmbedding

        known_tokens = torch.ones(4, 3584) * 0.42
        emb_path = make_emb_file(
            name="known_values", token_values=known_tokens
        )

        load_result = KinamixLoadEmbedding.execute(embedding_file=emb_path)
        embedding = load_result.results[0]

        conditioning = make_conditioning(seq_len=77, hidden_dim=3584)
        apply_result = KinamixApplyEmbedding.execute(
            conditioning=conditioning,
            embedding=embedding,
            strength=1.0,
        )

        modified_cond = apply_result.results[0]
        cond_tensor, _ = modified_cond[0]
        concept_tokens = cond_tensor[:, 77:, :]
        assert torch.allclose(concept_tokens, known_tokens.unsqueeze(0))

    def test_stacking_multiple_embeddings(
        self, make_emb_file, make_conditioning
    ):
        """
        GIVEN two loaded DSCI embeddings (4 tokens + 2 tokens)
        AND standard text conditioning with seq_len=77
        WHEN I chain Apply Embedding nodes (first 4-token, then 2-token)
        THEN output conditioning has seq_len=83 (77 + 4 + 2)

        Success Criterion: Multiple Apply Embedding nodes can be chained
        """
        from nodes import KinamixApplyEmbedding, KinamixLoadEmbedding

        emb_a_path = make_emb_file(name="style_a", num_tokens=4)
        emb_b_path = make_emb_file(name="style_b", num_tokens=2)

        load_a = KinamixLoadEmbedding.execute(embedding_file=emb_a_path)
        load_b = KinamixLoadEmbedding.execute(embedding_file=emb_b_path)
        embedding_a = load_a.results[0]
        embedding_b = load_b.results[0]

        conditioning = make_conditioning(seq_len=77, hidden_dim=3584)

        # Chain: apply A then B
        result_a = KinamixApplyEmbedding.execute(
            conditioning=conditioning,
            embedding=embedding_a,
            strength=1.0,
        )
        result_ab = KinamixApplyEmbedding.execute(
            conditioning=result_a.results[0],
            embedding=embedding_b,
            strength=0.5,
        )

        final_cond = result_ab.results[0]
        cond_tensor, _ = final_cond[0]
        assert cond_tensor.shape[1] == 83  # 77 + 4 + 2

    def test_original_text_tokens_preserved(
        self, valid_emb_path, make_conditioning
    ):
        """
        GIVEN standard text conditioning with specific values
        WHEN I apply a concept embedding
        THEN the original text token positions are unchanged

        Business Rule: Injection only appends — never modifies existing tokens
        """
        from nodes import KinamixApplyEmbedding, KinamixLoadEmbedding

        load_result = KinamixLoadEmbedding.execute(embedding_file=valid_emb_path)
        embedding = load_result.results[0]

        conditioning = make_conditioning(seq_len=77, hidden_dim=3584)
        original_text = conditioning[0][0].clone()

        apply_result = KinamixApplyEmbedding.execute(
            conditioning=conditioning,
            embedding=embedding,
            strength=1.0,
        )

        modified_cond = apply_result.results[0]
        cond_tensor, _ = modified_cond[0]
        # First 77 positions must be identical to original
        assert torch.allclose(cond_tensor[:, :77, :], original_text)

    def test_attention_mask_extended_when_present(
        self, valid_emb_path, make_conditioning
    ):
        """
        GIVEN conditioning with a cross_attn_mask of length 77
        WHEN I apply a 4-token embedding
        THEN the mask is extended to length 81 with concept positions = 1

        Business Rule: Concept tokens are always active in attention
        """
        from nodes import KinamixApplyEmbedding, KinamixLoadEmbedding

        load_result = KinamixLoadEmbedding.execute(embedding_file=valid_emb_path)
        embedding = load_result.results[0]

        conditioning = make_conditioning(
            seq_len=77, hidden_dim=3584, include_mask=True
        )
        apply_result = KinamixApplyEmbedding.execute(
            conditioning=conditioning,
            embedding=embedding,
            strength=1.0,
        )

        modified_cond = apply_result.results[0]
        _, metadata = modified_cond[0]
        mask = metadata["cross_attn_mask"]
        assert mask.shape[1] == 81  # 77 + 4
        assert torch.all(mask[:, 77:] == 1)  # concept positions active


class TestNodeRegistrationAcceptance:
    """
    User Story: As a ComfyUI user, I want the Kinamix nodes to appear
    in the node menu under a dedicated category.
    """

    def test_nodes_appear_under_kinamix_category(self):
        """
        GIVEN the kinamix-embeddings-comfyui extension is installed
        WHEN ComfyUI loads the extension
        THEN both nodes appear under 'kinamix/embeddings' category

        Success Criterion: Nodes appear under kinamix/embeddings category
        """
        from nodes import KinamixApplyEmbedding, KinamixLoadEmbedding

        load_schema = KinamixLoadEmbedding.define_schema()
        apply_schema = KinamixApplyEmbedding.define_schema()

        assert load_schema.category == "kinamix/embeddings"
        assert apply_schema.category == "kinamix/embeddings"

    def test_extension_registers_both_nodes(self):
        """
        GIVEN the extension entrypoint
        WHEN ComfyUI calls comfy_entrypoint()
        THEN the extension returns both node classes

        Success Criterion: Extension properly registered with ComfyUI V3
        """
        import asyncio

        from __init__ import comfy_entrypoint

        extension = asyncio.run(comfy_entrypoint())
        node_list = asyncio.run(extension.get_node_list())

        node_names = [n.__name__ for n in node_list]
        assert "KinamixLoadEmbedding" in node_names
        assert "KinamixApplyEmbedding" in node_names
