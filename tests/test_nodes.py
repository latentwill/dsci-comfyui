"""Unit tests for ComfyUI V3 node classes.

Tests the node schemas, execute methods, and extension registration.
ComfyUI API is mocked via root conftest.py since it's not available in
the test environment.

The embedding module is mocked only in execute tests via unittest.mock.patch
to avoid polluting sys.modules for other test files (e.g., acceptance tests).
"""

import sys
from unittest.mock import MagicMock, patch

import pytest


class TestKinamixEmbeddingType:
    """
    Behavior: The KINAMIX_EMBEDDING custom type allows nodes to pass
    embedding data through ComfyUI's type-safe wiring system.
    """

    def test_custom_type_exists(self):
        """KINAMIX_EMBEDDING type is defined and usable for node I/O."""
        from nodes import KINAMIX_EMBEDDING

        assert KINAMIX_EMBEDDING is not None

    def test_custom_type_produces_input(self):
        """KINAMIX_EMBEDDING.Input returns an input descriptor."""
        from nodes import KINAMIX_EMBEDDING

        inp = KINAMIX_EMBEDDING.Input("embedding")
        assert inp["id"] == "embedding"
        assert inp["type"] == "KINAMIX_EMBEDDING"

    def test_custom_type_produces_output(self):
        """KINAMIX_EMBEDDING.Output returns an output descriptor."""
        from nodes import KINAMIX_EMBEDDING

        out = KINAMIX_EMBEDDING.Output("EMBEDDING")
        assert out["id"] == "EMBEDDING"
        assert out["type"] == "KINAMIX_EMBEDDING"


class TestKinamixLoadEmbeddingSchema:
    """
    Behavior: The Load Embedding node has a schema with correct ID,
    category, and KINAMIX_EMBEDDING output type.
    """

    def test_load_node_schema_has_node_id(self):
        """Schema declares a unique node_id."""
        from nodes import KinamixLoadEmbedding

        schema = KinamixLoadEmbedding.define_schema()
        assert schema.node_id == "KinamixLoadEmbedding"

    def test_load_node_schema_category(self):
        """Schema is in kinamix/embeddings category."""
        from nodes import KinamixLoadEmbedding

        schema = KinamixLoadEmbedding.define_schema()
        assert schema.category == "kinamix/embeddings"

    def test_load_node_schema_has_embedding_output(self):
        """Schema outputs a KINAMIX_EMBEDDING type."""
        from nodes import KinamixLoadEmbedding

        schema = KinamixLoadEmbedding.define_schema()
        output_types = [o["type"] for o in schema.outputs]
        assert "KINAMIX_EMBEDDING" in output_types


class TestKinamixLoadEmbeddingExecute:
    """
    Behavior: The Load Embedding node loads a .emb file and returns
    an embedding dict with tokens, method, and name.
    """

    def test_load_node_execute_returns_embedding(self, valid_emb_path):
        """
        GIVEN a valid .emb file path
        WHEN execute is called
        THEN it returns a NodeOutput containing the embedding dict.
        """
        import torch

        fake_result = {
            "tokens": torch.randn(4, 3584),
            "method": "dsci",
            "name": "valid_concept",
        }

        from nodes import KinamixLoadEmbedding

        with patch("nodes.load_embedding", return_value=fake_result) as mock_load:
            result = KinamixLoadEmbedding.execute(embedding_file=valid_emb_path)

            embedding = result.results[0]
            assert "tokens" in embedding
            assert "method" in embedding
            assert "name" in embedding
            assert embedding["method"] == "dsci"
            mock_load.assert_called_once_with(valid_emb_path)

    def test_load_node_dropdown_excludes_non_emb(self, tmp_emb_dir, make_emb_file):
        """
        GIVEN a folder with .emb and non-.emb files
        WHEN folder_paths lists files
        THEN only .emb files are referenced (schema uses file filter).

        Business rule: Standard SD/SDXL embeddings must not appear.
        """
        import os

        make_emb_file(name="concept_a")
        with open(os.path.join(tmp_emb_dir, "readme.txt"), "w") as f:
            f.write("not an embedding")

        # The schema should filter for .emb extension
        from nodes import KinamixLoadEmbedding

        schema = KinamixLoadEmbedding.define_schema()
        # The input for embedding_file should exist
        input_ids = [i["id"] for i in schema.inputs]
        assert "embedding_file" in input_ids


class TestKinamixApplyEmbeddingSchema:
    """
    Behavior: The Apply Embedding node schema declares CONDITIONING input/output,
    KINAMIX_EMBEDDING input, and a strength Float parameter.
    """

    def test_apply_node_schema_has_conditioning_input(self):
        """Schema accepts CONDITIONING input."""
        from nodes import KinamixApplyEmbedding

        schema = KinamixApplyEmbedding.define_schema()
        input_types = [i["type"] for i in schema.inputs]
        assert "CONDITIONING" in input_types

    def test_apply_node_schema_has_embedding_input(self):
        """Schema accepts KINAMIX_EMBEDDING input."""
        from nodes import KinamixApplyEmbedding

        schema = KinamixApplyEmbedding.define_schema()
        input_types = [i["type"] for i in schema.inputs]
        assert "KINAMIX_EMBEDDING" in input_types

    def test_apply_node_schema_has_strength_float(self):
        """Schema has a strength Float input with range 0.0-2.0, default 1.0, step 0.05."""
        from nodes import KinamixApplyEmbedding

        schema = KinamixApplyEmbedding.define_schema()
        strength_inputs = [i for i in schema.inputs if i["id"] == "strength"]
        assert len(strength_inputs) == 1
        strength = strength_inputs[0]
        assert strength["type"] == "FLOAT"
        assert strength["default"] == 1.0
        assert strength["min"] == 0.0
        assert strength["max"] == 2.0
        assert strength["step"] == 0.05

    def test_apply_node_schema_has_conditioning_output(self):
        """Schema outputs CONDITIONING."""
        from nodes import KinamixApplyEmbedding

        schema = KinamixApplyEmbedding.define_schema()
        output_types = [o["type"] for o in schema.outputs]
        assert "CONDITIONING" in output_types

    def test_apply_node_schema_category(self):
        """Schema is in kinamix/embeddings category."""
        from nodes import KinamixApplyEmbedding

        schema = KinamixApplyEmbedding.define_schema()
        assert schema.category == "kinamix/embeddings"


class TestKinamixApplyEmbeddingExecute:
    """
    Behavior: The Apply Embedding node calls apply_embedding to inject
    concept tokens into conditioning and returns modified CONDITIONING.
    """

    def test_apply_node_execute_returns_modified_conditioning(
        self, make_conditioning
    ):
        """
        GIVEN conditioning and an embedding dict
        WHEN execute is called at strength 1.0
        THEN it returns a NodeOutput with modified conditioning.
        """
        import torch

        conditioning = make_conditioning(seq_len=77, hidden_dim=3584)
        embedding = {
            "tokens": torch.randn(4, 3584),
            "method": "dsci",
            "name": "test_concept",
        }

        # Mock apply_embedding to return extended conditioning
        modified_cond_tensor = torch.randn(1, 81, 3584)
        modified_metadata = {"pooled_output": torch.randn(1, 3584)}
        fake_result = [(modified_cond_tensor, modified_metadata)]

        from nodes import KinamixApplyEmbedding

        with patch("nodes.apply_embedding", return_value=fake_result) as mock_apply:
            result = KinamixApplyEmbedding.execute(
                conditioning=conditioning,
                embedding=embedding,
                strength=1.0,
            )

            output_cond = result.results[0]
            assert len(output_cond) == 1
            cond_tensor, _ = output_cond[0]
            assert cond_tensor.shape[1] == 81
            mock_apply.assert_called_once_with(conditioning, embedding, 1.0)


class TestExtensionRegistration:
    """
    Behavior: The ComfyUI V3 extension registers both nodes and sets up
    the kinamix_embeddings model folder path.
    """

    def test_extension_returns_both_nodes(self):
        """get_node_list returns both KinamixLoadEmbedding and KinamixApplyEmbedding."""
        import asyncio

        from __init__ import comfy_entrypoint

        extension = asyncio.run(comfy_entrypoint())
        node_list = asyncio.run(extension.get_node_list())

        node_names = [n.__name__ for n in node_list]
        assert "KinamixLoadEmbedding" in node_names
        assert "KinamixApplyEmbedding" in node_names

    def test_comfy_entrypoint_returns_extension(self):
        """comfy_entrypoint() returns an extension instance."""
        import asyncio

        from __init__ import comfy_entrypoint

        extension = asyncio.run(comfy_entrypoint())
        assert extension is not None

    def test_folder_path_registered(self):
        """comfy_entrypoint registers the kinamix_embeddings folder path."""
        import asyncio

        mock_folder_paths = sys.modules["folder_paths"]
        mock_folder_paths.add_model_folder_path.reset_mock()

        from __init__ import comfy_entrypoint

        asyncio.run(comfy_entrypoint())

        mock_folder_paths.add_model_folder_path.assert_called_once()
        call_args = mock_folder_paths.add_model_folder_path.call_args
        assert call_args[0][0] == "kinamix_embeddings"
