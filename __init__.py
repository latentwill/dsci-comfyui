"""ComfyUI extension for Kinamix DSCI concept embeddings.

Supports both V3 (comfy_entrypoint) and V1 (NODE_CLASS_MAPPINGS) registration
for compatibility across ComfyUI versions.
"""

import os

try:
    from comfy_api.latest import ComfyExtension
    import folder_paths

    # Register model folder immediately on import (needed for both V1 and V3)
    folder_paths.add_model_folder_path(
        "kinamix_embeddings",
        os.path.join(folder_paths.models_dir, "kinamix_embeddings"),
    )
except ImportError:
    # Standalone/test mode — ComfyUI not available
    ComfyExtension = object
    folder_paths = None

from .nodes import KinamixApplyEmbedding, KinamixLoadEmbedding


# ── V3 Registration (ComfyUI latest) ────────────────────────────────

class KinamixExtension(ComfyExtension):
    """Extension that registers Kinamix embedding nodes with ComfyUI."""

    async def get_node_list(self):
        return [KinamixLoadEmbedding, KinamixApplyEmbedding]


async def comfy_entrypoint():
    return KinamixExtension()


# ── V1 Registration (fallback for older ComfyUI) ────────────────────

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
