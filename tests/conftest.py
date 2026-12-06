"""Test setup that lets yello's modules load without Blender, inside a synthetic package so relative imports resolve."""

import importlib
import importlib.util
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_NAME = "yello_ext"


def _install_blender_stubs():
    """Register a minimal bpy module if it cannot be imported."""
    if "bpy" in sys.modules:
        return
    try:
        importlib.import_module("bpy")
    except ImportError:
        bpy = types.ModuleType("bpy")
        # pytest imports the add-on's __init__.py, which reads bpy.app.version.
        bpy.app = types.SimpleNamespace(version=(4, 2, 0))
        sys.modules["bpy"] = bpy


def _load_submodule(name: str):
    """Load repo_root/<name>.py as PACKAGE_NAME.<name> and return it."""
    if PACKAGE_NAME not in sys.modules:
        package = types.ModuleType(PACKAGE_NAME)
        package.__path__ = [str(REPO_ROOT)]
        sys.modules[PACKAGE_NAME] = package
    full_name = f"{PACKAGE_NAME}.{name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, REPO_ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = PACKAGE_NAME
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


_install_blender_stubs()
_load_submodule("vertex_animation")
