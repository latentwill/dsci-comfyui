"""ComfyUI custom-node entry point (isolated from ComfyUI's own nodes module)."""

if __package__:
    from .nodes import (
        KEFEmbeddingGuidance,
        KEFEmbeddingStack,
        KEFLoadEmbedding,
        KEFModelEmbeddingInfo,
    )
else:  # Direct file-based runners: load our file, never ComfyUI's top-level nodes.
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "_kef_local_nodes", Path(__file__).with_name("nodes.py")
    )
    _nodes = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_nodes)
    KEFEmbeddingGuidance = _nodes.KEFEmbeddingGuidance
    KEFEmbeddingStack = _nodes.KEFEmbeddingStack
    KEFLoadEmbedding = _nodes.KEFLoadEmbedding
    KEFModelEmbeddingInfo = _nodes.KEFModelEmbeddingInfo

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
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
