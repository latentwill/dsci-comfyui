"""ComfyUI V3 nodes for Kinamix DSCI concept embeddings."""

from comfy_api.latest import io
import folder_paths

from embedding import apply_embedding, load_embedding


KINAMIX_EMBEDDING = io.Custom("KINAMIX_EMBEDDING")


class KinamixLoadEmbedding(io.ComfyNode):
    """Load a trained Kinamix DSCI concept embedding from a .emb file."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KinamixLoadEmbedding",
            display_name="Load Kinamix Embedding",
            category="kinamix/embeddings",
            inputs=[
                io.Combo.Input(
                    "embedding_file",
                    options=folder_paths.get_filename_list(
                        "kinamix_embeddings"
                    ),
                ),
            ],
            outputs=[
                KINAMIX_EMBEDDING.Output("EMBEDDING"),
            ],
        )

    @classmethod
    def execute(cls, embedding_file):
        result = load_embedding(embedding_file)
        return io.NodeOutput(result)


class KinamixApplyEmbedding(io.ComfyNode):
    """Apply a loaded Kinamix DSCI concept embedding to conditioning."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KinamixApplyEmbedding",
            display_name="Apply Kinamix Embedding",
            category="kinamix/embeddings",
            inputs=[
                io.Conditioning.Input("conditioning"),
                KINAMIX_EMBEDDING.Input("embedding"),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                ),
            ],
            outputs=[
                io.Conditioning.Output("CONDITIONING"),
            ],
        )

    @classmethod
    def execute(cls, conditioning, embedding, strength):
        result = apply_embedding(conditioning, embedding, strength)
        return io.NodeOutput(result)
