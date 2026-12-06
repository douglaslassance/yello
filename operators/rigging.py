import math

import bpy
import mathutils

from .. import misc
from ..contexts import CursorContext, ModeContext, SelectionContext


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
