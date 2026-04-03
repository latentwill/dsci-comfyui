"""Root conftest — inject ComfyUI API mocks before any test collection.

Registers stub modules for comfy_api and folder_paths so that __init__.py
(which uses relative imports and depends on ComfyUI internals) can be
imported cleanly during pytest's package setup phase.

The project directory name (kinamix-embeddings-comfyui) contains hyphens,
which means pytest cannot auto-resolve it as a Python package. We work
around this by pre-registering the module in sys.modules under the name
that pytest's module_name_from_path() computes: "__init__".
"""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock


_PKG_ROOT = Path(__file__).parent


def _inject_comfy_mocks() -> None:
    """Inject stub modules for comfy_api and folder_paths if not already present."""
    if "comfy_api" not in sys.modules:
        sys.modules["comfy_api"] = MagicMock()
    if "comfy_api.latest" not in sys.modules:
        sys.modules["comfy_api.latest"] = MagicMock()
    if "folder_paths" not in sys.modules:
        sys.modules["folder_paths"] = MagicMock()


def _preload_package() -> None:
    """Pre-load the root package so pytest doesn't hit the relative-import error.

    Because the project directory name contains hyphens it is not a valid Python
    identifier, so pytest's resolve_package_path() bails out and later falls back
    to importing __init__.py under the module name "__init__" without a
    __package__ context — causing 'attempted relative import with no known parent
    package'.

    We load the package explicitly under a sanitised name and register it under
    both that name and "__init__" (the name pytest will look up) before collection
    starts, so pytest's early-exit `return sys.modules[module_name]` fires cleanly.
    """
    pkg_name = _PKG_ROOT.name.replace("-", "_")
    init_path = _PKG_ROOT / "__init__.py"

    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            init_path,
            submodule_search_locations=[str(_PKG_ROOT)],
        )
        pkg = importlib.util.module_from_spec(spec)
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg
        spec.loader.exec_module(pkg)

    # Register under "__init__" so pytest's importlib-mode cache lookup succeeds.
    if "__init__" not in sys.modules:
        sys.modules["__init__"] = sys.modules[pkg_name]


_inject_comfy_mocks()
_preload_package()
