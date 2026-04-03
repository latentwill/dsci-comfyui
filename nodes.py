"""ComfyUI nodes for Kinamix DSCI concept embeddings.

CFG Decomposition Workflow (recommended for best results):
  1. CLIP Encode (your prompt) → connect to KSampler NEGATIVE
  2. CLIP Encode (same prompt) → Apply Kinamix Embedding → KSampler POSITIVE
  3. Set KSampler cfg_scale = concept_scale (try 2.0-4.0, sweet spot is 3.0)

This replicates the CFG decomposition formula:
  v_guided = v_text + concept_scale * (v_concept - v_text)
which isolates the concept's contribution relative to text-only baseline.

Supports both V3 (define_schema/io.ComfyNode) and V1 (class attributes) registration
for compatibility across ComfyUI versions.
"""

import folder_paths

from .embedding import apply_embedding, load_embedding

# V3 imports (optional — graceful fallback for older ComfyUI)
try:
    from comfy_api.latest import io
    HAS_V3 = True
except ImportError:
    HAS_V3 = False

# ── V3 type (only used if V3 API available) ─────────────────────────
if HAS_V3:
    KINAMIX_EMBEDDING = io.Custom("KINAMIX_EMBEDDING")


# ── Load Embedding Node ─────────────────────────────────────────────

if HAS_V3:
    class _LoadBase(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="KinamixLoadEmbedding",
                display_name="Load Kinamix Embedding",
                category="Kinamix/Embeddings",
                inputs=[
                    io.Combo.Input(
                        "embedding_file",
                        options=folder_paths.get_filename_list("kinamix_embeddings"),
                    ),
                ],
                outputs=[KINAMIX_EMBEDDING.Output("EMBEDDING")],
            )

        @classmethod
        def execute(cls, embedding_file):
            full_path = folder_paths.get_full_path("kinamix_embeddings", embedding_file)
            result = load_embedding(full_path)
            return io.NodeOutput(result)
else:
    _LoadBase = object


class KinamixLoadEmbedding(_LoadBase):
    """Load a trained Kinamix DSCI concept embedding from a .emb file."""

    # V1 attributes (used by older ComfyUI for discovery + search)
    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("KINAMIX_EMBEDDING",)
    RETURN_NAMES = ("EMBEDDING",)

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


# ── Apply Embedding Node ────────────────────────────────────────────

if HAS_V3:
    class _ApplyBase(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="KinamixApplyEmbedding",
                display_name="Apply Kinamix Embedding",
                category="Kinamix/Embeddings",
                inputs=[
                    io.Conditioning.Input("conditioning"),
                    KINAMIX_EMBEDDING.Input("embedding"),
                    io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.05),
                ],
                outputs=[io.Conditioning.Output("CONDITIONING")],
            )

        @classmethod
        def execute(cls, conditioning, embedding, strength):
            result = apply_embedding(conditioning, embedding, strength)
            return io.NodeOutput(result)
else:
    _ApplyBase = object


class KinamixApplyEmbedding(_ApplyBase):
    """Apply a loaded Kinamix DSCI concept embedding to conditioning."""

    # V1 attributes
    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("CONDITIONING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            }
        }

    def execute(self, conditioning, embedding, strength):
        result = apply_embedding(conditioning, embedding, strength)
        return (result,)
