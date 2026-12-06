import datetime
import os

import bpy

from .. import animation, io, misc, vertex_animation
from ..contexts import (
    AnimationContext,
    DeformingMappablesContext,
    ModeContext,
    MutedFcurvesContext,
    SelectionContext,
    VisibleContext,
)


class ExportAnimationOperator(bpy.types.Operator):
    bl_idname = "object.export_animation"
    bl_label = "Export Animation"
    bl_description = "Export selection to animated FBX."

    include_children: bpy.props.BoolProperty(
        name="Include Children",
        description="Include child objects of the selection.",
        default=True,
    )  # pyright: ignore [reportInvalidTypeForm]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(bpy.data.filepath and context.mode and context.selected_objects)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context: bpy.types.Context) -> set[str]:
        objects = list(context.selected_objects)
        if self.include_children:
            for obj in list(objects):
                objects.extend(misc.get_children(obj, recursive=True))
        filename = os.path.splitext(bpy.data.filepath)[0] + ".fbx"
        io.export_fbx(objects, filename, animations=True, object_types={"ARMATURE"})
        return {"FINISHED"}


class ExportAnimatedMeshOperator(bpy.types.Operator):
    bl_idname = "object.export_animated_mesh"
    bl_label = "Export Animated Mesh"
    bl_description = (
        "Export selected animated meshes to Alembic or a vertex animation texture."
    )

    file_format: bpy.props.EnumProperty(
        name="File Format",
        description="The file format to export.",
        items=[
            ("ALEMBIC", "Alembic", "An Alembic cache"),
            (
                "VERTEX_ANIMATION_TEXTURE",
                "Vertex Animation Texture",
                (
                    "A GLB of the first frame and an EXR of its vertex positions "
                    "on every frame, which needs the same vertex count throughout"
                ),
            ),
        ],
        default="ALEMBIC",
    )  # pyright: ignore [reportInvalidTypeForm]

    normals: bpy.props.EnumProperty(
        name="Normals",
        description="Where each frame's vertex normals go.",
        items=[
            (
                vertex_animation.NORMALS_PACKED_IN_ALPHA,
                "Packed in Alpha",
                (
                    "Fold each normal into the alpha of its position texel, accurate "
                    "to about 0.04°. The EXR stays the size of the positions alone"
                ),
            ),
            (
                vertex_animation.NORMALS_BOTTOM_HALF,
                "Bottom Half",
                "Write normals in rows under the positions, doubling the EXR's height",
            ),
            (
                vertex_animation.NORMALS_SEPARATE_FILE,
                "Separate File",
                (
                    "Write normals to an 8 bit PNG beside the EXR, named after it with "
                    "a _normals suffix and accurate to about half a degree"
                ),
            ),
            (
                vertex_animation.NORMALS_NONE,
                "None",
                "Write no normals, so the game has to work them out",
            ),
        ],
        default=vertex_animation.NORMALS_PACKED_IN_ALPHA,
    )  # pyright: ignore [reportInvalidTypeForm]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(bpy.data.filepath and context.mode and context.selected_objects)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.prop(self, "file_format")
        if self.file_format == "VERTEX_ANIMATION_TEXTURE":
            layout.prop(self, "normals")

    def execute(self, context: bpy.types.Context) -> set[str]:
        if self.file_format == "VERTEX_ANIMATION_TEXTURE":
            return self._export_vertex_animation_texture(context)
        filename = os.path.splitext(bpy.data.filepath)[0] + ".abc"
        misc.make_writable(filename)
        bpy.ops.wm.alembic_export(
            apply_subdiv=True,
            check_existing=False,
            filepath=filename,
            selected=True,
            triangulate=True,
            use_instancing=False,
            uvs=False,
        )
        return {"FINISHED"}

    def _export_vertex_animation_texture(self, context: bpy.types.Context) -> set[str]:
        meshes = [obj for obj in context.selected_objects if obj.type == "MESH"]
        if not meshes:
            self.report({"ERROR"}, "Select at least one mesh.")
            return {"CANCELLED"}
        filename = os.path.splitext(bpy.data.filepath)[0] + ".glb"
        try:
            with ModeContext("OBJECT"):
                io.export_vertex_animation_texture(
                    meshes, filename, normals=self.normals
                )
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class ExportActionsOperator(bpy.types.Operator):
    bl_idname = "armature.export_actions"
    bl_label = "Export Actions"
    bl_description = (
        "Export all actions on the selected armature, "
        "baking deform bone transforms and excluding control rig bones."
    )

    file_format: bpy.props.EnumProperty(
        name="File Format",
        description="The file format to export.",
        items=[
            ("GLTF", "glTF", "glTF"),
            ("FBX", "FBX", "FBX"),
        ],
        default="GLTF",
    )  # pyright: ignore [reportInvalidTypeForm]

    materials: bpy.props.EnumProperty(
        name="Materials",
        description="How to handle materials on exported meshes (ignored with FBX).",
        items=[
            ("EXPORT", "Export", "Export all materials used by included objects."),
            (
                "PLACEHOLDER",
                "Placeholder",
                "Do not export materials but keep material slots.",
            ),
            (
                "VIEWPORT",
                "Viewport",
                "Export minimal materials as defined in viewport display.",
            ),
            ("NONE", "No Export", "Do not export materials."),
        ],
        default="EXPORT",
    )  # pyright: ignore [reportInvalidTypeForm]

    include_children: bpy.props.BoolProperty(
        name="Include Children",
        description="Include child objects of the armature.",
        default=True,
    )  # pyright: ignore [reportInvalidTypeForm]

    disable_armature_animation: bpy.props.BoolProperty(
        name="Disable Armature Animation",
        description=(
            "Ignore keys on the armature object itself so only bone animation "
            "is exported. The armature holds the first frame of its active action."
        ),
        default=True,
    )  # pyright: ignore [reportInvalidTypeForm]

    export_markers: bpy.props.BoolProperty(
        name="Export Markers",
        description=(
            "Add each action's pose markers to the extras of its animation "
            "(ignored with FBX)."
        ),
        default=True,
    )  # pyright: ignore [reportInvalidTypeForm]

    save_settings: bpy.props.BoolProperty(
        name="Save Settings",
        description="Remember export settings in the blend file.",
    )  # pyright: ignore [reportInvalidTypeForm]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if not bpy.data.filepath:
            return False
        obj = context.object
        return obj is not None and obj.type == "ARMATURE" and obj.mode == "OBJECT"

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(self)

    @staticmethod
    def _armature_transform_fcurves(
        skeleton: bpy.types.Object,
    ) -> list[bpy.types.FCurve]:
        """Return the object transform fcurves of actions the skeleton can play."""
        animation_data = skeleton.animation_data
        active_action = animation_data.action if animation_data else None
        fcurves = []
        for action in bpy.data.actions:
            if action == active_action or animation.get_action_bone_names(action):
                fcurves += animation.get_object_transform_fcurves(action)
        return fcurves

    @staticmethod
    def _hold_active_action_start(skeleton: bpy.types.Object) -> None:
        """Set the skeleton's own transform to the first frame of its active action."""
        action = skeleton.animation_data.action if skeleton.animation_data else None
        if action is None:
            return
        frame = action.frame_range[0]
        for fcurve in animation.get_object_transform_fcurves(action):
            values = getattr(skeleton, fcurve.data_path)
            values[fcurve.array_index] = fcurve.evaluate(frame)

    def execute(self, context: bpy.types.Context) -> set[str]:
        skeleton = context.object
        objects = [skeleton]
        if self.include_children:
            objects += misc.get_children(skeleton, recursive=True)

        extension = ".glb" if self.file_format == "GLTF" else ".fbx"
        filename = os.path.splitext(bpy.data.filepath)[0] + extension
        year = datetime.datetime.now().year
        misc.make_writable(filename)
        muted_fcurves = (
            self._armature_transform_fcurves(skeleton)
            if self.disable_armature_animation
            else []
        )
        with (
            VisibleContext(skeleton),
            AnimationContext(skeleton),
            MutedFcurvesContext(muted_fcurves),
            SelectionContext(),
            DeformingMappablesContext(objects),
        ):
            if muted_fcurves:
                self._hold_active_action_start(skeleton)
            misc.select_objects(objects)
            if self.file_format == "GLTF":
                bpy.ops.export_scene.gltf(
                    filepath=filename,
                    check_existing=False,
                    use_selection=True,
                    use_visible=False,
                    export_yup=True,
                    export_reset_pose_bones=True,
                    export_copyright=f"© {year} Douglas Lassance",
                    export_format="GLB",
                    export_all_vertex_colors=True,
                    export_bake_animation=True,
                    export_merge_animation="NONE",
                    export_apply=True,
                    export_animations=True,
                    export_animation_mode="ACTIONS",
                    export_def_bones=True,
                    export_materials=self.materials,
                    will_save_settings=self.save_settings,
                )
            else:
                bpy.ops.export_scene.fbx(
                    filepath=filename,
                    check_existing=False,
                    use_selection=True,
                    use_visible=False,
                    add_leaf_bones=False,
                    apply_scale_options="FBX_SCALE_NONE",
                    apply_unit_scale=True,
                    armature_nodetype="NULL",
                    axis_forward="-Z",
                    axis_up="Y",
                    bake_anim=True,
                    bake_anim_use_all_actions=True,
                    bake_anim_use_nla_strips=False,
                    bake_space_transform=False,
                    global_scale=1.0,
                    mesh_smooth_type="FACE",
                    object_types={"ARMATURE", "MESH"},
                    primary_bone_axis="Y",
                    secondary_bone_axis="X",
                    use_armature_deform_only=True,
                    use_space_transform=True,
                )
        if self.file_format == "GLTF" and self.export_markers:
            tagged = io.add_glb_action_markers(filename)
            self.report({"INFO"}, f"Added markers to {tagged} animation(s).")
        return {"FINISHED"}


class CleanupOrphanFcurvesOperator(bpy.types.Operator):
    """Remove fcurves whose data paths do not resolve on the active armature.

    Walks every action's slotted layer/strip/channelbag structure. For each
    channelbag, an fcurve is considered orphan when its data path cannot be
    resolved on the active armature (typically a bone that no longer exists).
    Channelbags where no fcurve resolves are skipped entirely, since the action
    targets a different rig.
    """

    bl_idname = "armature.cleanup_orphan_fcurves"
    bl_label = "Cleanup Orphan Fcurves"
    bl_description = (
        "Remove fcurves on bones that do not exist on the active armature, "
        "across all actions targeting this rig."
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return obj is not None and obj.type == "ARMATURE"

    def execute(self, context: bpy.types.Context) -> set[str]:
        skeleton = context.object
        path_resolve = skeleton.path_resolve
        removed_total = 0
        affected_actions = 0
        for action in bpy.data.actions:
            removed_in_action = 0
            for layer in action.layers:
                for strip in layer.strips:
                    if not hasattr(strip, "channelbags"):
                        continue
                    for channelbag in strip.channelbags:
                        if not channelbag.fcurves:
                            continue
                        orphans = []
                        valid_count = 0
                        for fcurve in channelbag.fcurves:
                            path = fcurve.data_path
                            if fcurve.array_index:
                                path = f"{path}[{fcurve.array_index}]"
                            try:
                                path_resolve(path)
                            except ValueError:
                                orphans.append(fcurve)
                            else:
                                valid_count += 1
                        if valid_count == 0:
                            continue
                        for fcurve in orphans:
                            channelbag.fcurves.remove(fcurve)
                            removed_in_action += 1
            if removed_in_action:
                affected_actions += 1
                removed_total += removed_in_action
        self.report(
            {"INFO"},
            f"Removed {removed_total} orphan fcurve(s) "
            f"from {affected_actions} action(s).",
        )
        return {"FINISHED"}
