"""Root conftest — inject ComfyUI API mocks before any test collection."""

import sys
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Fake ComfyUI io classes so nodes.py works correctly in test environment.
# ---------------------------------------------------------------------------

class _FakeNodeOutput:
    """io.NodeOutput(result) wraps results in a .results list."""

    def __init__(self, *results):
        self.results = list(results)


class _FakeSchema:
    """io.Schema(**kwargs) stores all keyword args as attributes."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class _FakeComfyNode:
    """Base class stub for io.ComfyNode."""
    pass


class _FakeCustomType:
    """io.Custom("TYPE_NAME") returns an object with .Input/.Output methods."""

    def __init__(self, name: str):
        self.name = name

    def Input(self, id: str, **kwargs):
        return {"id": id, "type": self.name, **kwargs}

    def Output(self, id: str, **kwargs):
        return {"id": id, "type": self.name, **kwargs}


class _FakeFloat:
    """io.Float with a static Input method."""

    @staticmethod
    def Input(id: str, **kwargs):
        return {"id": id, "type": "FLOAT", **kwargs}


class _FakeConditioning:
    """io.Conditioning with static Input/Output methods."""

    @staticmethod
    def Input(id: str, **kwargs):
        return {"id": id, "type": "CONDITIONING", **kwargs}

    @staticmethod
    def Output(id: str, **kwargs):
        return {"id": id, "type": "CONDITIONING", **kwargs}


class _FakeCombo:
    """io.Combo with a static Input method."""

    @staticmethod
    def Input(id: str, **kwargs):
        return {"id": id, "type": "COMBO", **kwargs}


# Build the mock io module with real fake classes
_mock_io = MagicMock()
_mock_io.NodeOutput = _FakeNodeOutput
_mock_io.Schema = _FakeSchema
_mock_io.ComfyNode = _FakeComfyNode
_mock_io.Custom = _FakeCustomType
_mock_io.Float = _FakeFloat
_mock_io.Conditioning = _FakeConditioning
_mock_io.Combo = _FakeCombo

# Build mock ComfyExtension base class
_MockComfyExtension = type("ComfyExtension", (), {})

# Guard: only inject mocks if comfy_api isn't already available
if "comfy_api" not in sys.modules:
    sys.modules["comfy_api"] = MagicMock()
    sys.modules["comfy_api.latest"] = MagicMock(
        io=_mock_io, ComfyExtension=_MockComfyExtension
    )
if "folder_paths" not in sys.modules:
    sys.modules["folder_paths"] = MagicMock()
