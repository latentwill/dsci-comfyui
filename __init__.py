"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

import os
import folder_paths

# Register embeddings folder for .emb file discovery
# Uses ComfyUI's default models/embeddings/ directory

from .nodes import KinamixLoadEmbedding, KinamixApplyEmbedding

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
