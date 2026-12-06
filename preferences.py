"""Yello's add-on preferences, where rigorous is found and its shortcuts rebound."""

import bpy
import rna_keymap_ui

from . import keymaps


class YelloPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    rigorous_path: bpy.props.StringProperty(
        name="rigorous",
        description=(
            "The rigorous program that reads a skeleton's bones into rig systems. "
            "Leave empty to use the one on the PATH"
        ),
        subtype="FILE_PATH",
    )  # pyright: ignore [reportInvalidTypeForm]

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.prop(self, "rigorous_path")
        layout.label(text="Keymap")
        column = layout.column()
        keyconfig = context.window_manager.keyconfigs.user
        for keymap, item in keymaps.user_items(keyconfig):
            column.context_pointer_set("keymap", keymap)
            rna_keymap_ui.draw_kmi([], keyconfig, keymap, item, column, 0)
