import bpy
from bpy.types import Panel

LABEL_FACTOR: float = 0.28


def _labeled_row(layout: bpy.types.UILayout, label: str) -> bpy.types.UILayout:
    """Return an aligned row of buttons behind a label, the label column the same width in every panel."""
    split = layout.split(factor=LABEL_FACTOR)
    split.label(text=label)
    return split.row(align=True)


class YELLO_PT_file(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_label = "File"
    bl_category = "Yello"
    bl_order = 0

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        col = layout.column(align=True)
        col.operator("object.make_writable", icon="OUTLINER_DATA_GP_LAYER")
        col.operator("object.open_containing_folder", icon="FILE_FOLDER")


class YELLO_PT_modeling(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_label = "Modeling"
    bl_category = "Yello"
    bl_order = 1

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        col = layout.column(align=True)
        col.operator("object.generate_inverted_hull", icon="META_CUBE")
        col.operator("object.slice_meshes_with_collection", icon="MOD_BUILD")
        col.separator()
        col.operator("object.export_mesh", icon="MESH_MONKEY")
        col.operator("object.export_meshes", icon="COMMUNITY")


class YELLO_PT_rigging(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_label = "Rigging"
    bl_category = "Yello"
    bl_order = 2

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        col = layout.column(align=True)
        col.operator("pose.create_bone_aligned_object", icon="EMPTY_DATA")
        col.operator("armature.distribute_bones_evenly", icon="CURVE_PATH")
        col.operator("armature.align_bones", icon="CON_TRACKTO")
        col.operator("armature.align_bone_rolls", icon="ORIENTATION_GIMBAL")
        col.operator("armature.normalize_bone_roll", icon="TRACKING_CLEAR_BACKWARDS")
        col.operator("armature.generate_twist_bones", icon="FORCE_MAGNETIC")
        col.operator("armature.generate_blend_bone", icon="ORIENTATION_GLOBAL")
        col.separator()
        col.operator("object.transfer_weights", icon="MOD_VERTEX_WEIGHT")


class YELLO_PT_animation(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_label = "Animation"
    bl_category = "Yello"
    bl_order = 3

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        col = layout.column(align=True)
        col.operator("armature.cleanup_orphan_fcurves", icon="BRUSH_DATA")
        col.separator()
        col.operator("object.export_animation", icon="ONIONSKIN_ON")
        col.operator("object.export_animated_mesh", icon="MOD_SOFT")
        col.operator("armature.export_actions", icon="RENDER_ANIMATION")


class YELLO_PT_shading(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_label = "Shading"
    bl_category = "Yello"
    bl_order = 4

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        buttons = _labeled_row(layout, "Normals")
        buttons.operator("object.smooth_normals", text="Smooth", icon="MOD_SMOOTH")
        buttons.operator("object.reset_normals", text="Reset", icon="X")
        layout.operator("object.set_vertex_color", icon="VPAINT_HLT")
