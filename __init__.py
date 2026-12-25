"""ComfyUI custom-node entry point (isolated from ComfyUI's own nodes module)."""

if __package__:
    from .nodes import (
        DSCIEmbeddingGuidance,
        DSCIEmbeddingStack,
        DSCILoadEmbedding,
        KEFEmbeddingGuidance,
        KEFEmbeddingStack,
        KEFLoadEmbedding,
    )
else:  # Direct file-based runners: load our file, never ComfyUI's top-level nodes.
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "_dsci_local_nodes", Path(__file__).with_name("nodes.py")
    )
    _nodes = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_nodes)
    DSCIEmbeddingGuidance = _nodes.DSCIEmbeddingGuidance
    DSCIEmbeddingStack = _nodes.DSCIEmbeddingStack
    DSCILoadEmbedding = _nodes.DSCILoadEmbedding
    KEFEmbeddingGuidance = _nodes.KEFEmbeddingGuidance
    KEFEmbeddingStack = _nodes.KEFEmbeddingStack
    KEFLoadEmbedding = _nodes.KEFLoadEmbedding

NODE_CLASS_MAPPINGS = {
    "DSCILoadEmbedding": DSCILoadEmbedding,
    "DSCIEmbeddingStack": DSCIEmbeddingStack,
    "DSCIEmbeddingGuidance": DSCIEmbeddingGuidance,
    "KEFLoadEmbedding": KEFLoadEmbedding,
    "KEFEmbeddingStack": KEFEmbeddingStack,
    "KEFEmbeddingGuidance": KEFEmbeddingGuidance,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DSCILoadEmbedding": "Load DSCI Embedding",
    "DSCIEmbeddingStack": "DSCI Embedding Stack",
    "DSCIEmbeddingGuidance": "DSCI Embedding Guidance",
    "KEFLoadEmbedding": "Load DSCI Embedding (Legacy KEF)",
    "KEFEmbeddingStack": "DSCI Embedding Stack (Legacy KEF)",
    "KEFEmbeddingGuidance": "DSCI Embedding Guidance (Legacy KEF)",
}
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
