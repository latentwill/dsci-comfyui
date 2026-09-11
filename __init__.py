"""KEF's clean ComfyUI custom-node entry point."""
try:
    from .nodes import KEFEmbeddingGuidance, KEFEmbeddingStack, KEFLoadEmbedding, KEFModelEmbeddingInfo
except ImportError:  # Direct imports used by Python test runners.
    from nodes import KEFEmbeddingGuidance, KEFEmbeddingStack, KEFLoadEmbedding, KEFModelEmbeddingInfo

NODE_CLASS_MAPPINGS = {
    "KEFLoadEmbedding": KEFLoadEmbedding,
    "KEFEmbeddingStack": KEFEmbeddingStack,
    "KEFEmbeddingGuidance": KEFEmbeddingGuidance,
    "KEFModelEmbeddingInfo": KEFModelEmbeddingInfo,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "KEFLoadEmbedding": "Load KEF Embedding",
    "KEFEmbeddingStack": "KEF Embedding Stack",
    "KEFEmbeddingGuidance": "KEF Embedding Guidance",
    "KEFModelEmbeddingInfo": "KEF Model & Embedding Info",
}
