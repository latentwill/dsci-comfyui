"""KEF ComfyUI nodes, with stable legacy Kinamix workflow identifiers."""

from .nodes import (
    KEFLoadEmbedding,
    KEFEmbeddingStack,
    KEFEmbeddingGuidance,
    KEFModelEmbeddingInfo,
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
from .cfg_tri_nodes import (
    NODE_CLASS_MAPPINGS as _CFGTRI_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _CFGTRI_DISPLAY_MAPPINGS,
)

NODE_CLASS_MAPPINGS = {
    "KEFLoadEmbedding": KEFLoadEmbedding,
    "KEFEmbeddingStack": KEFEmbeddingStack,
    "KEFEmbeddingGuidance": KEFEmbeddingGuidance,
    "KEFModelEmbeddingInfo": KEFModelEmbeddingInfo,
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
    "KEFLoadEmbedding": "Load KEF Embedding",
    "KEFEmbeddingStack": "KEF Embedding Stack",
    "KEFEmbeddingGuidance": "KEF Embedding Guidance",
    "KEFModelEmbeddingInfo": "KEF Model & Embedding Info",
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

NODE_CLASS_MAPPINGS.update(_CFGTRI_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_CFGTRI_DISPLAY_MAPPINGS)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
