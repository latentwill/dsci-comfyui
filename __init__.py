"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

from .nodes import (
    KinamixLoadEmbedding,
    KinamixApplyEmbedding,
    KinamixDFG,
    KinamixMultiEmbedding,
    KinamixVOnlyApply,
    KinamixVOnlyPatch,
    KinamixNoiseCorrupt,
    KinamixGatedAttn1Apply,
    KinamixGatedAttn1Patch,
    KinamixDualKVApply,
    KinamixDualKVPatch,
    KinamixOutputDFG,
    KinamixCorridorKVApply,
    KinamixCorridorKVPatch,
)

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
    "KinamixDFG": KinamixDFG,
    "KinamixMultiEmbedding": KinamixMultiEmbedding,
    "KinamixVOnlyApply": KinamixVOnlyApply,
    "KinamixVOnlyPatch": KinamixVOnlyPatch,
    "KinamixNoiseCorrupt": KinamixNoiseCorrupt,
    "KinamixGatedAttn1Apply": KinamixGatedAttn1Apply,
    "KinamixGatedAttn1Patch": KinamixGatedAttn1Patch,
    "KinamixDualKVApply": KinamixDualKVApply,
    "KinamixDualKVPatch": KinamixDualKVPatch,
    "KinamixOutputDFG": KinamixOutputDFG,
    "KinamixCorridorKVApply": KinamixCorridorKVApply,
    "KinamixCorridorKVPatch": KinamixCorridorKVPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
    "KinamixDFG": "Kinamix DFG",
    "KinamixMultiEmbedding": "Kinamix Multi Embedding",
    "KinamixVOnlyApply": "Kinamix V-Only Apply",
    "KinamixVOnlyPatch": "Kinamix V-Only Patch",
    "KinamixNoiseCorrupt": "Kinamix Noise Corrupt",
    "KinamixGatedAttn1Apply": "Kinamix Gated attn1 Apply",
    "KinamixGatedAttn1Patch": "Kinamix Gated attn1 Patch",
    "KinamixDualKVApply": "Kinamix Dual KV Apply",
    "KinamixDualKVPatch": "Kinamix Dual KV Patch",
    "KinamixOutputDFG": "Kinamix Output DFG",
    "KinamixCorridorKVApply": "Kinamix Corridor KV Apply",
    "KinamixCorridorKVPatch": "Kinamix Corridor KV Patch",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
