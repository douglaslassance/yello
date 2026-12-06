from collections.abc import Callable

import bpy
from bpy.types import Panel

from . import rigging


def _armature_state(
    context: bpy.types.Context, shown: Callable[[bpy.types.Context], bool]
) -> bool:
    """Return a toggle's pressed state for the selected active armature, unpressed for anything else."""
    obj = context.object
    return (
        obj is not None
        and obj.type == "ARMATURE"
        and obj.select_get()
        and shown(context)
    )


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
        layout.operator("object.import_skeleton", icon="IMPORT")
        buttons = _labeled_row(layout, "Show")
        for category, icon in (
            (rigging.DEFORMERS_COLLECTION, "BONE_DATA"),
            (rigging.MAPPABLES_COLLECTION, "LINKED"),
            (rigging.INTERNALS_COLLECTION, "MODIFIER"),
            (rigging.CONTROLS_COLLECTION, "ARMATURE_DATA"),
        ):
            buttons.operator(
                "armature.toggle_bone_category",
                text=category,
                icon=icon,
                depress=_armature_state(
                    context,
                    lambda context, category=category: rigging.category_shown(
                        context.object, category
                    ),
                ),
            ).category = category
        buttons = _labeled_row(layout, "")
        buttons.operator(
            "armature.toggle_meshes",
            text="Mesh",
            icon="OUTLINER_OB_MESH",
            depress=_armature_state(
                context, lambda context: rigging.meshes_shown(context.object)
            ),
        )
        buttons.operator(
            "armature.toggle_influence",
            text="Influence",
            icon="MOD_VERTEX_WEIGHT",
            depress=_armature_state(
                context, lambda context: rigging.influence_shown(context.object)
            ),
        )
        buttons.operator(
            "armature.toggle_in_front",
            text="In Front",
            icon="XRAY",
            depress=_armature_state(
                context, lambda context: context.object.show_in_front
            ),
        )
        # The shading's own setting, since view3d.toggle_xray flips the bones' X-ray overlay in Pose mode.
        shading = context.space_data.shading
        buttons.prop(
            shading,
            "show_xray_wireframe" if shading.type == "WIREFRAME" else "show_xray",
            text="X-ray",
            icon="XRAY",
            toggle=True,
        )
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
        buttons = _labeled_row(layout, "Control Rig")
        buttons.operator(
            "armature.build_control_rig", text="Generate", icon="ARMATURE_DATA"
        )
        buttons.operator("armature.remove_control_rig", text="Remove", icon="X")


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
