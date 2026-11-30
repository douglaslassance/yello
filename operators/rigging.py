import math
import re
from collections.abc import Callable

import bpy
import mathutils
from bpy_extras.io_utils import ImportHelper

from .. import animation, misc, rigging
from ..contexts import CursorContext, ModeContext, SelectionContext

UNIFORM_SCALE_TOLERANCE: float = 1e-4


def _scale_location_keys(actions: list[bpy.types.Action], factor: float) -> None:
    """Scale every location key by factor, since applying an armature's scale leaves its clips' translations in the old units."""
    for action in actions:
        fcurves = animation.get_action_fcurves(action)
        for fcurve in fcurves or []:
            path = fcurve.data_path
            if not (path.startswith("pose.bones[") and path.endswith(".location")):
                continue
            for keyframe in fcurve.keyframe_points:
                keyframe.co.y *= factor
                keyframe.handle_left.y *= factor
                keyframe.handle_right.y *= factor
            fcurve.update()


def _prepare_armature(
    context: bpy.types.Context,
    armature: bpy.types.Object,
    actions: list[bpy.types.Action],
    apply_transforms: bool,
) -> int:
    """Put the armature at rest, its transforms applied when asked and its bone lengths fitted, and return how many bones it fitted."""
    if armature.animation_data:
        armature.animation_data.action = None
        for track in list(armature.animation_data.nla_tracks):
            armature.animation_data.nla_tracks.remove(track)
    for pose_bone in armature.pose.bones:
        pose_bone.matrix_basis.identity()
    if apply_transforms:
        scale = armature.matrix_world.to_scale()
        uniform = max(scale) - min(scale) < UNIFORM_SCALE_TOLERANCE
        for obj in [armature] + misc.get_children(armature, recursive=True):
            misc.apply_transforms(obj)
        if uniform and abs(scale.x - 1.0) > UNIFORM_SCALE_TOLERANCE:
            _scale_location_keys(actions, scale.x)
    context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    fitted = rigging.fit_bone_lengths(armature.data.edit_bones)
    bpy.ops.object.mode_set(mode="OBJECT")
    return fitted


class ImportSkeletonOperator(bpy.types.Operator, ImportHelper):
    """Import a glTF character's skeleton and meshes ready for Generate Control Rig."""

    bl_idname = "object.import_skeleton"
    bl_label = "Import Skeleton"
    bl_description = (
        "Import a glTF or GLB without bone shapes, with its bone lengths fitted and "
        "the armature at rest, so Generate Control Rig can run right after"
    )
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".glb"
    filter_glob: bpy.props.StringProperty(
        default="*.glb;*.gltf",
        options={"HIDDEN"},
    )  # pyright: ignore [reportInvalidTypeForm]

    apply_transforms: bpy.props.BoolProperty(
        name="Apply Transforms",
        description=(
            "Apply the armature's transforms, such as Meshy's 0.01 scale, and scale "
            "its clips' translations to match. Off keeps the file as it was written"
        ),
        default=True,
    )  # pyright: ignore [reportInvalidTypeForm]

    keep_animations: bpy.props.BoolProperty(
        name="Keep Animations",
        description=(
            "Keep the file's clips as actions, with the armature left at rest. "
            "Off deletes them, for a character you will animate from scratch"
        ),
        default=True,
    )  # pyright: ignore [reportInvalidTypeForm]

    def execute(self, context: bpy.types.Context) -> set[str]:
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        objects_before = set(bpy.data.objects)
        actions_before = set(bpy.data.actions)
        bpy.ops.import_scene.gltf(filepath=self.filepath, disable_bone_shape=True)
        imported = [obj for obj in bpy.data.objects if obj not in objects_before]
        actions = [
            action for action in bpy.data.actions if action not in actions_before
        ]
        armatures = [obj for obj in imported if obj.type == "ARMATURE"]
        if not self.keep_animations:
            for armature in armatures:
                armature.animation_data_clear()
            for action in actions:
                bpy.data.actions.remove(action)
            actions = []
        for action in actions:
            action.use_fake_user = True
        fitted = sum(
            _prepare_armature(context, armature, actions, self.apply_transforms)
            for armature in armatures
        )
        if armatures:
            misc.select_objects(armatures)
        meshes = sum(obj.type == "MESH" for obj in imported)
        self.report(
            {"INFO"},
            f"Imported {len(armatures)} armature(s), {meshes} mesh(es) and "
            f"{len(actions)} action(s), and fitted {fitted} bone lengths.",
        )
        return {"FINISHED"}


def _minimize_bone_roll(bone: bpy.types.EditBone) -> None:
    """Snap the bone's roll to the nearest 90° increment closest to zero."""
    roll = bone.roll
    if roll == 0:
        return
    sign = 1 if roll < 0 else -1
    while True:
        new_roll = roll + math.pi / 2.0 * sign
        if abs(roll) < abs(new_roll):
            break
        roll = new_roll
    bone.roll = roll


_SIDE_PATTERNS: list[re.Pattern] = [
    re.compile(r"^(?P<side>Left|Right)[_\-\.]?(?P<base>.+)$", re.IGNORECASE),
    re.compile(r"^(?P<base>.+?)[_\-\.]?(?P<side>Left|Right)$", re.IGNORECASE),
    re.compile(r"^(?P<side>[LR])[_\-\.](?P<base>.+)$", re.IGNORECASE),
    re.compile(r"^(?P<base>.+)[_\-\.](?P<side>[LR])$", re.IGNORECASE),
]


def _conform_bone_side_name(name: str) -> str | None:
    """Return the bone name normalized to the .L / .R suffix convention.

    Detects any Left/Right/L/R token at the start or end of the name,
    strips it along with any adjoining separator (_, -, or .), and appends
    the canonical .L or .R suffix. Returns None if no side token is found
    or if the name already ends with .L or .R.
    """
    if name.endswith((".L", ".R")):
        return None
    for pattern in _SIDE_PATTERNS:
        match = pattern.fullmatch(name)
        if match:
            side_token = match.group("side").upper()
            base = match.group("base")
            suffix = "L" if side_token in ("L", "LEFT") else "R"
            return f"{base}.{suffix}"
    return None


SHOW_MODES: set[str] = {"OBJECT", "POSE", "EDIT_ARMATURE"}


def _toggle_bone_visibility(
    context: bpy.types.Context,
    matches: Callable[[bpy.types.Bone | bpy.types.EditBone], bool],
) -> bool:
    """Hide or show every matching bone together, following the first one, and return whether any matched."""
    bones = rigging.visibility_bones(context, matches)
    if not bones:
        return False
    should_hide = not bones[0].hide
    for bone in bones:
        bone.hide = should_hide
    return True


class ToggleDeformerVisibilityOperator(bpy.types.Operator):
    """Toggle the visibility of all deforming bones uniformly based on the first one."""

    bl_idname = "armature.toggle_deformer_visibility"
    bl_label = "Show Deformers"
    bl_description = (
        "Show or hide all deforming bones together, based on the state of the first one"
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        if obj is None or obj.type != "ARMATURE" or not obj.select_get():
            return False
        return context.mode in SHOW_MODES

    def execute(self, context: bpy.types.Context) -> set[str]:
        if not _toggle_bone_visibility(context, lambda bone: bone.use_deform):
            self.report({"WARNING"}, "No deforming bones found.")
            return {"CANCELLED"}
        return {"FINISHED"}


class ToggleInFrontOperator(bpy.types.Operator):
    """Toggle drawing the selected armatures in front of other objects, following the active one."""

    bl_idname = "armature.toggle_in_front"
    bl_label = "Show In Front"
    bl_description = "Draw the selected armatures in front of other objects or not, based on the state of the active one"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return (
            obj is not None
            and obj.type == "ARMATURE"
            and obj.select_get()
            and context.mode in SHOW_MODES
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        armatures = {
            obj for obj in context.selected_objects if obj.type == "ARMATURE"
        } | {context.object}
        show_in_front = not context.object.show_in_front
        for armature in armatures:
            armature.show_in_front = show_in_front
        return {"FINISHED"}


class ToggleControlRigVisibilityOperator(bpy.types.Operator):
    """Toggle the visibility of all control rig controls uniformly based on the first one."""

    bl_idname = "armature.toggle_control_rig_visibility"
    bl_label = "Show Control Rig"
    bl_description = "Show or hide all control rig controls together, based on the state of the first one"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        if obj is None or obj.type != "ARMATURE" or not obj.select_get():
            return False
        return context.mode in SHOW_MODES and rigging.has_control_rig(obj)

    def execute(self, context: bpy.types.Context) -> set[str]:
        if not _toggle_bone_visibility(
            context, lambda bone: rigging.CONTROL_SUFFIX in bone.name
        ):
            self.report({"WARNING"}, "No control rig controls found.")
            return {"CANCELLED"}
        return {"FINISHED"}


class AlignBoneRollsOperator(bpy.types.Operator):
    bl_idname = "armature.align_bone_rolls"
    bl_label = "Align Bone Rolls"
    bl_description = "Align bone rolls to the plane formed by the angle between bones."

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        if obj is None or obj.mode != "EDIT":
            return False
        editable_bones = context.editable_bones
        if not editable_bones:
            return False
        return len([b for b in editable_bones if b.select]) >= 2

    def execute(self, context: bpy.types.Context) -> set[str]:
        armature = context.object
        identity = mathutils.Vector((1.0, 1.0, 1.0))
        if armature.scale != identity:
            self.report(
                {"ERROR"},
                "Armature has an unapplied scale. Apply the transform before aligning bone rolls.",
            )
            return {"CANCELLED"}
        bones, error = misc.validate_bone_chain(
            [b for b in context.editable_bones if b.select]
        )
        if error:
            self.report({"ERROR"}, error)
            return {"FINISHED"}
        first_bone_vector = bones[0].tail - bones[0].head
        last_bone_vector = bones[-1].tail - bones[-1].head
        normal = first_bone_vector.cross(last_bone_vector).normalized()
        intersections = mathutils.geometry.intersect_line_line(
            bones[0].head,
            bones[0].head + first_bone_vector * 10,
            bones[-1].tail,
            bones[-1].tail + last_bone_vector * 10,
        )
        if not intersections:
            self.report(
                {"WARNING"},
                "Could not align bone rolls probably because they form a straight line",
            )
            return {"FINISHED"}
        intersection = intersections[0]
        with CursorContext():
            bpy.context.scene.cursor.location = intersection + normal
            bpy.ops.armature.calculate_roll(type="CURSOR")
        return {"FINISHED"}


class AlignBonesOperator(bpy.types.Operator):
    bl_idname = "armature.align_bones"
    bl_label = "Align Bones"
    bl_description = "Align bones to the plane formed by the angle between the first and last bone of a chain."

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return obj is not None and obj.mode == "EDIT"

    def execute(self, context: bpy.types.Context) -> set[str]:
        bones, error = misc.validate_bone_chain(
            [b for b in context.editable_bones if b.select]
        )
        if error:
            self.report({"ERROR"}, error)
            return {"FINISHED"}
        start = bones[0].head
        mid = bones[0].tail
        end = bones[-1].tail
        normal = (mid - start).cross(end - mid).normalized()
        for bone in bones[1:-1]:
            bone_vector = bone.tail - bone.head
            projected_vector = misc.get_projected_vector(bone_vector, normal)
            bone.tail = projected_vector + bone.head
        return {"FINISHED"}


class CreateBoneAlignedObjectOperator(bpy.types.Operator):
    bl_idname = "pose.create_bone_aligned_object"
    bl_label = "Create Bone Aligned Object"
    bl_description = "Creates an empty object aligned to the active bone in pose mode."

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return obj is not None and obj.mode == "POSE"

    def execute(self, context: bpy.types.Context) -> set[str]:
        pose_bone = context.active_pose_bone
        if not pose_bone:
            self.report({"ERROR"}, "One bone should be selected and active.")
            return {"FINISHED"}
        bone = pose_bone.id_data
        matrix_final = bone.matrix_world @ pose_bone.matrix
        obj = bpy.data.objects.new("Test", None)
        collection = misc.create_collection("Bone Aligned")
        collection.objects.link(obj)
        obj.name = bone.name
        obj.matrix_world = matrix_final
        obj.empty_display_size = 0.25
        obj.empty_display_type = "ARROWS"
        return {"FINISHED"}


class DistributeBonesEvenlyOperator(bpy.types.Operator):
    bl_idname = "armature.distribute_bones_evenly"
    bl_label = "Distribute Bones Evenly"
    bl_description = "Straighen a chain and distribute bone length evenly."

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return obj is not None and obj.mode == "EDIT"

    def execute(self, context: bpy.types.Context) -> set[str]:
        bones, error = misc.validate_bone_chain(
            [b for b in context.editable_bones if b.select]
        )
        if error:
            self.report({"ERROR"}, error)
            return {"FINISHED"}
        head = bones[0].head
        overarching_vector = bones[-1].tail - head
        length = overarching_vector.length
        normalized = overarching_vector.normalized()
        bone_count = len(bones)
        for bone_number, bone in enumerate(bones[:-1], start=1):
            bone.tail = head + normalized * length / bone_count * bone_number
        for bone in bones:
            bone.roll = 0
        return {"FINISHED"}


class GenerateTwistBonesOperator(bpy.types.Operator):
    _count_key = "yello_generate_twist_bones_count"

    bl_idname = "armature.generate_twist_bones"
    bl_label = "Generate Twist Bones"
    bl_description = "Generate twist bone chains parented to the selected bones."

    count: bpy.props.IntProperty(name="Count", default=3)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return obj is not None and obj.mode == "EDIT"

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        bones = context.editable_bones
        if not bones:
            self.report({"ERROR"}, "At least one bone should be selected")
            return {"FINISHED"}
        if self._count_key in bpy.context.scene.world:
            self.count = bpy.context.scene.world[self._count_key]
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context: bpy.types.Context) -> set[str]:
        bones = context.editable_bones
        for bone in bones:
            length = bone.length / float(self.count)
            direction = (bone.tail - bone.head).normalized()
            previous = bone
            edit_bones = context.object.data.edit_bones
            createds = []
            for number in range(self.count):
                splits = bone.name.split(".")
                name = ".".join(splits[:-1] + [f"Twist.{number + 1:03d}", splits[-1]])
                new_bone = edit_bones.new(name)
                new_bone.envelope_weight = bone.envelope_weight
                new_bone.envelope_distance = bone.envelope_distance
                new_bone.head_radius = bone.head_radius * 1.25
                new_bone.tail_radius = bone.tail_radius * 1.24
                new_bone.head = bone.head + direction * length * number
                new_bone.tail = new_bone.head + direction * length
                new_bone.roll = bone.roll
                new_bone.parent = previous
                if new_bone.head == previous.tail:
                    new_bone.use_connect = True
                createds.append(new_bone.name)
                previous = new_bone
            bone.use_deform = False
        with ModeContext("POSE"):
            for created in createds:
                bpy.context.object.pose.bones[created].bone.hide = True
        bpy.context.scene.world[self._count_key] = self.count
        return {"FINISHED"}


class GenerateBlendBoneOperator(bpy.types.Operator):
    bl_idname = "armature.generate_blend_bone"
    bl_label = "Generate Blend Bone"
    bl_description = (
        "Generate intermediary bone rotated halfway between two selected bones."
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return obj is not None and obj.mode == "EDIT"

    def execute(self, context: bpy.types.Context) -> set[str]:
        bones, error = misc.validate_bone_chain(
            [b for b in context.editable_bones if b.select]
        )
        if error:
            self.report({"ERROR"}, error)
            return {"FINISHED"}
        splits = bones[-1].name.split(".")
        edit_bones = context.object.data.edit_bones
        new_name = ".".join(splits[:-1] + ["Blend", splits[-1]])
        for child in bones[0].children:
            if child.name == new_name:
                new_bone = child
                break
        else:
            new_bone = edit_bones.new(new_name)
        new_bone.envelope_weight = bones[-1].envelope_weight
        new_bone.envelope_distance = bones[-1].envelope_distance
        new_bone.head_radius = bones[-1].head_radius
        new_bone.tail_radius = bones[-1].tail_radius
        new_bone.head = bones[-1].head
        parent_bone_vector = bones[0].head - bones[0].tail
        child_bone_vector = bones[-1].tail - bones[-1].head
        if bones[0].length <= bones[-1].length:
            tail = (parent_bone_vector) + (child_bone_vector).normalized() * bones[
                0
            ].length
        else:
            tail = (child_bone_vector) + (parent_bone_vector).normalized() * bones[
                -1
            ].length
        new_bone.tail = tail.normalized() * 4.0 + new_bone.head
        new_bone.parent = bones[0]
        normal = parent_bone_vector.cross(child_bone_vector)
        bpy.ops.armature.select_all(action="DESELECT")
        with CursorContext():
            bpy.context.scene.cursor.location = normal + new_bone.head
            bpy.context.object.data.edit_bones.active = new_bone
            bpy.ops.armature.calculate_roll(type="CURSOR")
        with ModeContext("POSE"):
            bpy.context.object.pose.bones[new_bone.name].bone.hide = True
        return {"FINISHED"}


class BuildControlRigOperator(bpy.types.Operator):
    bl_idname = "armature.build_control_rig"
    bl_label = "Generate Control Rig"
    bl_description = (
        "Classify the armature's bones into rig systems and build control bones "
        "within the armature. Deform bones are wired to the controls with Copy "
        "Transforms constraints."
    )

    apply_transform: bpy.props.BoolProperty(
        name="Apply All Transforms",
        description=(
            "Apply the object transforms of the armature and its children before "
            "building, so control placement is computed in a clean coordinate space"
        ),
        default=True,
    )  # pyright: ignore [reportInvalidTypeForm]

    minimize_bone_rolls: bpy.props.BoolProperty(
        name="Minimize Bone Rolls",
        description=(
            "Snap the roll of bones the controls do not orient, such as the legs "
            "and spine, to the nearest 90 degree increment closest to zero before "
            "building. Only applies in strict mode, since loose mode never modifies "
            "the skeleton"
        ),
        default=True,
    )  # pyright: ignore [reportInvalidTypeForm]

    mode: bpy.props.EnumProperty(
        name="Mode",
        description=(
            "How the control rig reconciles with the deform skeleton. Both modes "
            "build the same controls with the same orientation, so animation "
            "transfers between rigs built in either mode. Strict expects a conformed "
            "skeleton and validates it before building; loose builds over an "
            "untouched skeleton to keep source animations compatible"
        ),
        items=[
            (
                rigging.BUILD_MODE_STRICT,
                "Strict",
                (
                    "Require the skeleton to already follow Yello's convention, for "
                    "example the pelvis pointing down. Deform bones are rolled to match "
                    "the controls that drive them, and any bone that breaks the "
                    "convention is reported so you can fix it or cancel before building. "
                    "Use this for skeletons you author and clean up yourself"
                ),
            ),
            (
                rigging.BUILD_MODE_LOOSE,
                "Loose",
                (
                    "Build over a skeleton you must not modify, such as a Mixamo or Meshy "
                    "import you want to keep animation compatible. Hidden offset bones "
                    "bridge each control to its deform bone, so the controls match strict "
                    "mode while the deform skeleton stays untouched and source animations "
                    "still load in the engine"
                ),
            ),
        ],
        default=rigging.BUILD_MODE_STRICT,
    )  # pyright: ignore [reportInvalidTypeForm]

    reclassify: bpy.props.BoolProperty(
        name="Re-classify Bones",
        description=(
            "Classify the bones again with Ollama instead of reusing the result "
            "stored on the armature from a previous build. Enable this after adding, "
            "removing, or renaming bones"
        ),
        default=False,
    )  # pyright: ignore [reportInvalidTypeForm]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return (
            obj is not None
            and obj.type == "ARMATURE"
            and obj.select_get()
            and obj.mode == "OBJECT"
        )

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.prop(self, "mode")
        layout.prop(self, "apply_transform")
        if rigging.load_systems(context.object) is not None:
            layout.prop(self, "reclassify")
        rolls = layout.column()
        rolls.enabled = self.mode == rigging.BUILD_MODE_STRICT
        rolls.prop(self, "minimize_bone_rolls")

    def execute(self, context: bpy.types.Context) -> set[str]:
        skeleton = context.object

        systems = None if self.reclassify else rigging.load_systems(skeleton)
        if systems is None:
            systems, message, raw = rigging.classify_skeleton(skeleton)
            self.report({"INFO"}, f"Ollama: {raw}")
            if not systems:
                self.report({"ERROR"}, message)
                return {"CANCELLED"}
            self.report({"INFO"}, message)
        else:
            self.report({"INFO"}, "Reusing stored bone classification.")

        if self.apply_transform:
            objects = [skeleton] + misc.get_children(skeleton, recursive=True)
            for obj in objects:
                misc.apply_transforms(obj)

        findings = rigging.diagnose_skeleton(skeleton, systems)
        if self.mode == rigging.BUILD_MODE_STRICT and findings:
            for finding in findings:
                self.report({"WARNING"}, finding)
            self.report(
                {"ERROR"},
                "Skeleton does not match Yello convention (strict mode). "
                "Fix the reported issues or use Loose mode.",
            )
            return {"CANCELLED"}

        all_bone_names = rigging.extract_bone_names(systems)

        hitbox_bone_names = rigging.collect_hitbox_bone_names(skeleton)

        bpy.ops.object.mode_set(mode="POSE")
        rigging.remove_control_rig_bones(skeleton)

        bpy.ops.object.mode_set(mode="EDIT")
        fitted = rigging.fit_bone_lengths(skeleton.data.edit_bones)
        if fitted:
            self.report({"INFO"}, f"Fitted {fitted} bone lengths to their children.")
        if self.minimize_bone_rolls and self.mode == rigging.BUILD_MODE_STRICT:
            for edit_bone in skeleton.data.edit_bones:
                _minimize_bone_roll(edit_bone)
        bone_data = {}
        for name in all_bone_names:
            if name in skeleton.data.edit_bones:
                edit_bone = skeleton.data.edit_bones[name]
                bone_data[name] = {
                    "head": edit_bone.head.copy(),
                    "tail": edit_bone.tail.copy(),
                    "roll": edit_bone.roll,
                }
        hitbox_bone_data = {}
        for name in hitbox_bone_names:
            if name in skeleton.data.edit_bones:
                edit_bone = skeleton.data.edit_bones[name]
                hitbox_bone_data[name] = {
                    "head": edit_bone.head.copy(),
                    "tail": edit_bone.tail.copy(),
                    "roll": edit_bone.roll,
                }
        rigging.build_control_bones(skeleton.data, systems, bone_data, self.mode)
        rigging.build_hitbox_control_bones(skeleton.data, hitbox_bone_data)
        bpy.ops.object.mode_set(mode="OBJECT")

        prefix = skeleton.name
        shapes = {
            "circle": rigging.get_or_create_shape(
                f"{prefix}_Circle_Shape", rigging.create_circle_shape
            ),
            "box": rigging.get_or_create_shape(
                f"{prefix}_Box_Shape", rigging.create_box_shape
            ),
            "diamond": rigging.get_or_create_shape(
                f"{prefix}_Diamond_Shape", rigging.create_diamond_shape
            ),
            "sphere": rigging.get_or_create_shape(
                f"{prefix}_Sphere_Shape", rigging.create_sphere_shape
            ),
            "square": rigging.get_or_create_shape(
                f"{prefix}_Square_Shape", rigging.create_square_shape
            ),
            "master": rigging.get_or_load_shape(
                "base_controller.034", f"{prefix}_Master_Shape"
            ),
            "pelvis_hips": rigging.get_or_load_shape(
                "other_controller.003", f"{prefix}_Pelvis_Shape"
            ),
            "hitbox": rigging.get_or_load_shape(
                "other_controller.002", f"{prefix}_Hitbox_Shape"
            ),
        }
        shapes_container = rigging.get_or_create_control_rig_container(
            skeleton, "Shapes"
        )
        curves_container = rigging.get_or_create_control_rig_container(
            skeleton, "Curves"
        )
        for shape in shapes.values():
            if shape is not None:
                rigging.parent_to_control_rig(shape, shapes_container)

        bpy.ops.object.mode_set(mode="POSE")
        rigging.setup_control_rig_pose(skeleton, systems, shapes)
        spine_curve = rigging.setup_spine_splineik(
            skeleton, systems, context, bone_data, curves_container
        )
        rigging.apply_adaptive_control_scales(skeleton, systems)
        rigging.setup_hitbox_controls_pose(
            skeleton, hitbox_bone_names, shapes.get("hitbox")
        )
        rigging.setup_hitbox_visibility_toggle(skeleton, hitbox_bone_names)
        bpy.ops.object.mode_set(mode="OBJECT")

        context.view_layer.objects.active = skeleton
        bpy.ops.object.mode_set(mode="POSE")
        rigging.wire_deform_constraints(skeleton, systems, spine_curve)
        rigging.wire_hitbox_constraints(skeleton, hitbox_bone_names)
        bpy.ops.object.mode_set(mode="OBJECT")

        rigging.store_systems(skeleton, systems)

        skeleton.show_in_front = False
        skeleton.data.display_type = "WIRE"
        skeleton.data.show_bone_custom_shapes = True
        skeleton.data.show_bone_colors = True

        context.view_layer.objects.active = skeleton
        bpy.context.scene.frame_set(bpy.context.scene.frame_current)
        self.report({"INFO"}, "Control rig built.")
        return {"FINISHED"}


class RemoveControlRigOperator(bpy.types.Operator):
    bl_idname = "armature.remove_control_rig"
    bl_label = "Remove Control Rig"
    bl_description = "Remove all control bones and their constraints from the armature."

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return (
            obj is not None
            and obj.type == "ARMATURE"
            and obj.select_get()
            and obj.mode == "OBJECT"
            and rigging.has_control_rig(obj)
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        skeleton = context.object
        control_bone_names = [
            b.name
            for b in skeleton.data.bones
            if rigging.CONTROL_SUFFIX in b.name or rigging.MECHANISM_SUFFIX in b.name
        ]
        if not control_bone_names:
            self.report({"WARNING"}, "No control rig bones found.")
            return {"CANCELLED"}
        bpy.ops.object.mode_set(mode="POSE")
        rigging.remove_control_rig_bones(skeleton)
        rigging.remove_control_rig_containers(skeleton)
        if rigging.SYSTEMS_PROPERTY_NAME in skeleton.data:
            del skeleton.data[rigging.SYSTEMS_PROPERTY_NAME]
        self.report({"INFO"}, f"Removed {len(control_bone_names)} control rig bones.")
        return {"FINISHED"}


class ConformBoneSideNamesOperator(bpy.types.Operator):
    bl_idname = "armature.conform_bone_side_names"
    bl_label = "Conform Bone Name"
    bl_description = (
        "Rename bones to use the .L / .R suffix convention, stripping any "
        "Left/Right/L/R prefix or suffix and its separator (_, -, or .)."
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return obj is not None and obj.type == "ARMATURE" and obj.mode == "EDIT"

    def execute(self, context: bpy.types.Context) -> set[str]:
        renamed = 0
        for bone in context.object.data.edit_bones:
            new_name = _conform_bone_side_name(bone.name)
            if new_name is not None:
                bone.name = new_name
                renamed += 1
        self.report({"INFO"}, f"Renamed {renamed} bone(s).")
        return {"FINISHED"}


class NormalizeBoneRollOperator(bpy.types.Operator):
    bl_idname = "armature.normalize_bone_roll"
    bl_label = "Minimize Bone Roll"
    bl_description = "Rotate the roll of selected bones by 90° steps until it is as close to zero as possible."

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        return obj is not None and obj.mode == "EDIT"

    def execute(self, context: bpy.types.Context) -> set[str]:
        for bone in context.editable_bones:
            _minimize_bone_roll(bone)
        return {"FINISHED"}


class TransferWeightsOperator(bpy.types.Operator):
    bl_idname = "object.transfer_weights"
    bl_label = "Transfer Weights"
    bl_description = (
        "Transfer vertex group weights from the last selected mesh (source) "
        "to all other selected meshes (targets)."
    )

    apply_data_transfer: bpy.props.BoolProperty(
        name="Apply Data Transfer",
        description="Apply the Data Transfer modifier after transferring weights.",
        default=True,
    )  # pyright: ignore [reportInvalidTypeForm]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != "OBJECT":
            return False
        active = context.active_object
        if not active or active.type != "MESH":
            return False
        targets = [
            obj
            for obj in context.selected_objects
            if obj.type == "MESH" and obj != active
        ]
        return len(targets) >= 1

    def execute(self, context: bpy.types.Context) -> set[str]:
        source = context.active_object
        targets = [
            obj
            for obj in context.selected_objects
            if obj.type == "MESH" and obj != source
        ]
        source_armature = next(
            (
                mod.object
                for mod in source.modifiers
                if mod.type == "ARMATURE" and mod.object
            ),
            None,
        )
        with SelectionContext():
            for target in targets:
                bpy.ops.object.select_all(action="DESELECT")
                target.select_set(True)
                source.select_set(True)
                context.view_layer.objects.active = source
                bpy.ops.object.data_transfer(
                    data_type="VGROUP_WEIGHTS",
                    use_create=True,
                    vert_mapping="POLYINTERP_NEAREST",
                    layers_select_src="ALL",
                    layers_select_dst="NAME",
                )
                if self.apply_data_transfer:
                    context.view_layer.objects.active = target
                    data_transfer_modifier = next(
                        (
                            mod
                            for mod in target.modifiers
                            if mod.type == "DATA_TRANSFER"
                        ),
                        None,
                    )
                    if data_transfer_modifier:
                        bpy.ops.object.modifier_apply(
                            modifier=data_transfer_modifier.name
                        )
                if source_armature:
                    existing = next(
                        (mod for mod in target.modifiers if mod.type == "ARMATURE"),
                        None,
                    )
                    if existing:
                        existing.object = source_armature
                    else:
                        armature_modifier = target.modifiers.new(
                            name="Armature", type="ARMATURE"
                        )
                        armature_modifier.object = source_armature
        self.report({"INFO"}, f"Transferred weights to {len(targets)} object(s).")
        return {"FINISHED"}
