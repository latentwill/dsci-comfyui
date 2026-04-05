"""ComfyUI custom nodes for Kinamix DSCI concept embeddings."""

from .nodes import (
    KinamixLoadEmbedding,
    KinamixApplyEmbedding,
    KinamixApplyEmbeddingQwen,
    KinamixDFG,
    KinamixMultiEmbedding,
    KinamixVOnlyApply,
    KinamixVOnlyPatch,
    KinamixGatedAttn1Apply,
    KinamixGatedAttn1Patch,
    KinamixCorridorKVApply,
    KinamixCorridorKVPatch,
    KinamixActivationSteeringApply,
    KinamixActivationSteeringPatch,
    KinamixDoubleBlockApply,
    KinamixDoubleBlockPatch,
    KinamixPostInputApply,
    KinamixPostInputPatch,
)

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
    "KinamixApplyEmbeddingQwen": KinamixApplyEmbeddingQwen,
    "KinamixDFG": KinamixDFG,
    "KinamixMultiEmbedding": KinamixMultiEmbedding,
    "KinamixVOnlyApply": KinamixVOnlyApply,
    "KinamixVOnlyPatch": KinamixVOnlyPatch,
    "KinamixGatedAttn1Apply": KinamixGatedAttn1Apply,
    "KinamixGatedAttn1Patch": KinamixGatedAttn1Patch,
    "KinamixCorridorKVApply": KinamixCorridorKVApply,
    "KinamixCorridorKVPatch": KinamixCorridorKVPatch,
    "KinamixActivationSteeringApply": KinamixActivationSteeringApply,
    "KinamixActivationSteeringPatch": KinamixActivationSteeringPatch,
    "KinamixDoubleBlockApply": KinamixDoubleBlockApply,
    "KinamixDoubleBlockPatch": KinamixDoubleBlockPatch,
    "KinamixPostInputApply": KinamixPostInputApply,
    "KinamixPostInputPatch": KinamixPostInputPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
    "KinamixApplyEmbeddingQwen": "Apply Embedding Qwen",
    "KinamixDFG": "Kinamix DFG",
    "KinamixMultiEmbedding": "Kinamix Multi Embedding",
    "KinamixVOnlyApply": "Kinamix V-Only Apply",
    "KinamixVOnlyPatch": "Kinamix V-Only Patch",
    "KinamixGatedAttn1Apply": "Kinamix Gated attn1 Apply",
    "KinamixGatedAttn1Patch": "Kinamix Gated attn1 Patch",
    "KinamixCorridorKVApply": "Kinamix Corridor KV Apply",
    "KinamixCorridorKVPatch": "Kinamix Corridor KV Patch",
    "KinamixActivationSteeringApply": "Kinamix Activation Steering Apply",
    "KinamixActivationSteeringPatch": "Kinamix Activation Steering Patch",
    "KinamixDoubleBlockApply": "Kinamix Double Block Apply",
    "KinamixDoubleBlockPatch": "Kinamix Double Block Patch",
    "KinamixPostInputApply": "Kinamix Post Input Apply",
    "KinamixPostInputPatch": "Kinamix Post Input Patch",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
