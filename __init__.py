"""ComfyUI V3 extension for Kinamix DSCI concept embeddings."""

import os

try:
    from comfy_api.latest import ComfyExtension
    import folder_paths
except ImportError:
    # Standalone/test mode — ComfyUI not available
    ComfyExtension = object
    folder_paths = None

from .nodes import KinamixApplyEmbedding, KinamixLoadEmbedding


class KinamixExtension(ComfyExtension):
    """Extension that registers Kinamix embedding nodes with ComfyUI."""

    async def get_node_list(self):
        return [KinamixLoadEmbedding, KinamixApplyEmbedding]


async def comfy_entrypoint():
    folder_paths.add_model_folder_path(
        "kinamix_embeddings",
        os.path.join(folder_paths.models_dir, "kinamix_embeddings"),
    )
    return KinamixExtension()
