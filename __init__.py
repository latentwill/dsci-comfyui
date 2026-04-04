"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

from .nodes import (
    KinamixLoadEmbedding,
    KinamixApplyEmbedding,
    KinamixDFG,
    KinamixMultiEmbedding,
    KinamixVOnlyApply,
    KinamixVOnlyPatch,
    KinamixTimestepSchedule,
    KinamixNoiseCorrupt,
    KinamixGatedAttn1Apply,
    KinamixGatedAttn1Patch,
    KinamixLatentBlend,
    KinamixConceptCFG,
)

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
    "KinamixDFG": KinamixDFG,
    "KinamixMultiEmbedding": KinamixMultiEmbedding,
    "KinamixVOnlyApply": KinamixVOnlyApply,
    "KinamixVOnlyPatch": KinamixVOnlyPatch,
    "KinamixTimestepSchedule": KinamixTimestepSchedule,
    "KinamixNoiseCorrupt": KinamixNoiseCorrupt,
    "KinamixGatedAttn1Apply": KinamixGatedAttn1Apply,
    "KinamixGatedAttn1Patch": KinamixGatedAttn1Patch,
    "KinamixLatentBlend": KinamixLatentBlend,
    "KinamixConceptCFG": KinamixConceptCFG,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
    "KinamixDFG": "Kinamix DFG",
    "KinamixMultiEmbedding": "Kinamix Multi Embedding",
    "KinamixVOnlyApply": "Kinamix V-Only Apply",
    "KinamixVOnlyPatch": "Kinamix V-Only Patch",
    "KinamixTimestepSchedule": "Kinamix Timestep Schedule",
    "KinamixNoiseCorrupt": "Kinamix Noise Corrupt",
    "KinamixGatedAttn1Apply": "Kinamix Gated attn1 Apply",
    "KinamixGatedAttn1Patch": "Kinamix Gated attn1 Patch",
    "KinamixLatentBlend": "Kinamix Latent Blend",
    "KinamixConceptCFG": "Kinamix Concept CFG",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
