"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

from .nodes import (
    KinamixLoadEmbedding,
    KinamixApplyEmbedding,
    KinamixDFG,
    KinamixMultiEmbedding,
    KinamixSlerp,
    KinamixOrtho,
    KinamixVOnlyApply,
    KinamixVOnlyPatch,
    KinamixGatedApply,
    KinamixGatedPatch,
)

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
    "KinamixDFG": KinamixDFG,
    "KinamixMultiEmbedding": KinamixMultiEmbedding,
    "KinamixSlerp": KinamixSlerp,
    "KinamixOrtho": KinamixOrtho,
    "KinamixVOnlyApply": KinamixVOnlyApply,
    "KinamixVOnlyPatch": KinamixVOnlyPatch,
    "KinamixGatedApply": KinamixGatedApply,
    "KinamixGatedPatch": KinamixGatedPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
    "KinamixDFG": "Kinamix DFG",
    "KinamixMultiEmbedding": "Kinamix Multi Embedding",
    "KinamixSlerp": "Kinamix SLERP",
    "KinamixOrtho": "Kinamix Ortho",
    "KinamixVOnlyApply": "Kinamix V-Only Apply",
    "KinamixVOnlyPatch": "Kinamix V-Only Patch",
    "KinamixGatedApply": "Kinamix Gated Apply",
    "KinamixGatedPatch": "Kinamix Gated Patch",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
