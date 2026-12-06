"""Hands an armature's bones to rigorous, which reads them into rig systems."""

import json
import shutil
import subprocess
from typing import Any

import bpy

# Seconds to wait, past the 600 rigorous gives its model.
TIMEOUT: int = 660


def executable() -> str | None:
    """Return the rigorous yello's preferences name, else the one on the PATH."""
    addon = bpy.context.preferences.addons.get(__package__)
    path = addon.preferences.rigorous_path if addon else ""
    return bpy.path.abspath(path) if path else shutil.which("rigorous")


def classify(
    bones: list[tuple[str, str | None]], program: str | None
) -> tuple[list[dict[str, Any]] | None, str]:
    """Return the systems rigorous reads from bones and their parents, with what it said, or None and why it could not."""
    if program is None:
        return None, (
            "rigorous was not found. Set its path in yello's preferences or put it "
            "on the PATH"
        )
    hierarchy = json.dumps([{"name": name, "parent": parent} for name, parent in bones])
    try:
        result = subprocess.run(
            [program, "classify", "-", "--json"],
            input=hierarchy,
            check=False,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, f"rigorous could not run: {error}"
    said = result.stderr.strip()
    if result.returncode != 0:
        return None, said or f"rigorous exited with {result.returncode}"
    try:
        return json.loads(result.stdout), said
    except json.JSONDecodeError:
        return None, f"rigorous printed no systems: {result.stdout[:300]}"
