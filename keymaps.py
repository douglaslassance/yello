"""Shortcuts Yello adds to whichever keymap Blender uses, such as Industry Compatible, which has none for pose mode."""

import bpy

_keymap_items: list[tuple[bpy.types.KeyMap, bpy.types.KeyMapItem]] = []


def register() -> None:
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    # Blender running in the background has no add-on keyconfig.
    if keyconfig is None:
        return
    keymap = keyconfig.keymaps.new(name="Object Non-modal", space_type="EMPTY")
    item = keymap.keymap_items.new("object.posemode_toggle", "TAB", "PRESS", ctrl=True)
    _keymap_items.append((keymap, item))


def unregister() -> None:
    for keymap, item in _keymap_items:
        keymap.keymap_items.remove(item)
    _keymap_items.clear()


def user_items(
    keyconfig: bpy.types.KeyConfig,
) -> list[tuple[bpy.types.KeyMap, bpy.types.KeyMapItem]]:
    """Return the user keyconfig's copy of each shortcut Yello adds, the one Blender saves edits to."""
    items = []
    for keymap, item in _keymap_items:
        user_keymap = keyconfig.keymaps.get(keymap.name)
        if user_keymap is None:
            continue
        for user_item in user_keymap.keymap_items:
            if user_item.idname == item.idname:
                items.append((user_keymap, user_item))
                break
    return items
