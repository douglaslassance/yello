"""Reloads Yello in place whenever one of its source files changes, when it runs from a git checkout."""

import importlib
import os
import sys
import traceback
from pathlib import Path

import bpy

PACKAGE_DIRECTORY: Path = Path(__file__).parent
POLL_INTERVAL: float = 1.0
SKIPPED_DIRECTORIES: set[str] = {"__pycache__", "tests"}

_source_times: dict[str, float] = {}


def is_development_checkout() -> bool:
    """Return whether Yello runs from a git checkout rather than an installed release."""
    return (PACKAGE_DIRECTORY / ".git").exists()


def read_source_times() -> dict[str, float]:
    """Return the modification time of every Python source of the add-on, skipping hidden folders like .venv."""
    times = {}
    for root, directories, files in os.walk(PACKAGE_DIRECTORY):
        directories[:] = [
            directory
            for directory in directories
            if not directory.startswith(".") and directory not in SKIPPED_DIRECTORIES
        ]
        for name in files:
            if name.endswith(".py"):
                path = os.path.join(root, name)
                times[path] = os.path.getmtime(path)
    return times


def reload_package() -> None:
    """Unregister Yello, drop its modules and register it again from the files on disk."""
    package = sys.modules[__package__]
    try:
        package.unregister()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    for name in [name for name in sys.modules if name.startswith(__package__ + ".")]:
        del sys.modules[name]
    importlib.reload(package)
    package.register()
    _redraw_everything()


def _redraw_everything() -> None:
    """Redraw every area, since Blender only redraws a panel once the mouse moves over it."""
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()


def _watch() -> float | None:
    """Timer that reloads the add-on once its sources change, handing over to the timer of the fresh module."""
    global _source_times
    times = read_source_times()
    if times == _source_times:
        return POLL_INTERVAL
    _source_times = times
    try:
        reload_package()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("Yello failed to reload, it will try again on the next change.")
        # Unregistering the old add-on removed this timer, so it has to come back to see the fix.
        if bpy.app.timers.is_registered(_watch):
            return POLL_INTERVAL
        bpy.app.timers.register(_watch, first_interval=POLL_INTERVAL, persistent=True)
        return None
    print("Yello reloaded.")
    return None


def register() -> None:
    global _source_times
    if not is_development_checkout():
        return
    _source_times = read_source_times()
    bpy.app.timers.register(_watch, first_interval=POLL_INTERVAL, persistent=True)


def unregister() -> None:
    if bpy.app.timers.is_registered(_watch):
        bpy.app.timers.unregister(_watch)
