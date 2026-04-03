"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

from .nodes import (
    KinamixLoadEmbedding,
    KinamixApplyEmbedding,
    KinamixCFGDecomp,
    KinamixMultiEmbedding,
)

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
    "KinamixCFGDecomp": KinamixCFGDecomp,
    "KinamixMultiEmbedding": KinamixMultiEmbedding,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
    "KinamixCFGDecomp": "Kinamix CFG Decomposition",
    "KinamixMultiEmbedding": "Kinamix Multi Embedding",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
