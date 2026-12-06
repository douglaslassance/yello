"""Yello's add-on preferences, where its shortcuts can be found and rebound."""

import bpy
import rna_keymap_ui

from . import keymaps


class YelloPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.label(text="Keymap")
        column = layout.column()
        keyconfig = context.window_manager.keyconfigs.user
        for keymap, item in keymaps.user_items(keyconfig):
            column.context_pointer_set("keymap", keymap)
            rna_keymap_ui.draw_kmi([], keyconfig, keymap, item, column, 0)
