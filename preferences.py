"""Yello's add-on preferences, for the version control systems Make Writable uses and the shortcuts."""

import bpy
import rna_keymap_ui

from . import keymaps


class YelloPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    use_git_along: bpy.props.BoolProperty(
        name="Git Along",
        description="Claim files with Git Along when making them writable",
        default=True,
    )
    use_git_lfs: bpy.props.BoolProperty(
        name="Git LFS",
        description="Lock files Git LFS marks as lockable when making them writable",
        default=True,
    )
    use_perforce: bpy.props.BoolProperty(
        name="Perforce",
        description="Open files for edit in Perforce when making them writable",
        default=True,
    )
    use_plastic: bpy.props.BoolProperty(
        name="Plastic SCM",
        description="Check out files in Plastic SCM when making them writable",
        default=True,
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.label(text="Make Writable")
        column = layout.column()
        column.prop(self, "use_git_along")
        column.prop(self, "use_git_lfs")
        column.prop(self, "use_perforce")
        column.prop(self, "use_plastic")
        layout.label(text="Keymap")
        column = layout.column()
        keyconfig = context.window_manager.keyconfigs.user
        for keymap, item in keymaps.user_items(keyconfig):
            column.context_pointer_set("keymap", keymap)
            rna_keymap_ui.draw_kmi([], keyconfig, keymap, item, column, 0)
