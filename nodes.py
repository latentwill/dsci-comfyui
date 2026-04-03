"""ComfyUI V1 nodes for Kinamix DSCI concept embeddings.

CFG Decomposition Workflow (recommended for best results):
  1. CLIP Encode (your prompt) → connect to KSampler NEGATIVE
  2. CLIP Encode (same prompt) → Apply Kinamix Embedding → KSampler POSITIVE
  3. Set KSampler cfg_scale = concept_scale (try 2.0-4.0, sweet spot is 3.0)

This replicates the CFG decomposition formula:
  v_guided = v_text + concept_scale * (v_concept - v_text)
which isolates the concept's contribution relative to text-only baseline.
"""

import folder_paths

from .embedding import apply_embedding, load_embedding


class KinamixLoadEmbedding:
    """Load a trained Kinamix DSCI concept embedding from a .emb file."""

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("KINAMIX_EMBEDDING",)
    RETURN_NAMES = ("embedding",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "embedding_file": (folder_paths.get_filename_list("kinamix_embeddings"),),
            }
        }

    def execute(self, embedding_file):
        full_path = folder_paths.get_full_path("kinamix_embeddings", embedding_file)
        result = load_embedding(full_path)
        return (result,)


class KinamixApplyEmbedding:
    """Apply a loaded Kinamix DSCI concept embedding to conditioning."""

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        result = apply_embedding(conditioning, embedding, strength)
        return (result,)
