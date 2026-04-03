"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

import os
import folder_paths

# Register kinamix_embeddings folder with .emb extension support.
# ComfyUI's built-in "embeddings" folder only supports .safetensors/.pt/.ckpt etc.
# Our .emb files need a custom folder registration.
KINAMIX_EMB_DIR = os.path.join(folder_paths.models_dir, "embeddings")
KINAMIX_EXTENSIONS = {".emb", ".pt", ".safetensors"}
folder_paths.folder_names_and_paths["kinamix_embeddings"] = (
    [KINAMIX_EMB_DIR],
    KINAMIX_EXTENSIONS,
)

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
