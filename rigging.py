import json
import logging
import math
import re
from collections.abc import Collection, Sequence
from enum import Enum
from typing import Any, NamedTuple

import bpy
import mathutils
import numpy as np

logger = logging.getLogger(__name__)

from . import dracula, rigorous
from .control_shapes import ARC_SHAPE_SWEEP, CHEST_SHAPE_SWEEP, HEADPHONE_SHAPE_SWEEP

SystemDict = dict[str, Any]
BoneDataDict = dict[str, dict[str, Any]]


def classify_skeleton(
    skeleton: bpy.types.Object,
) -> tuple[list[SystemDict] | None, str]:
    """Return the systems rigorous reads from the skeleton's bones and their parents, with what it said."""
    bones = [
        (bone.name, bone.parent.name if bone.parent else None)
        for bone in skeleton.data.bones
        if not is_rig_bone(bone)
    ]
    return rigorous.classify(bones, rigorous.executable())


CONTROL_SUFFIX: str = "_Control"
OFFSET_WORD: str = "Offset"  # an internal bone holding a deform bone's frame under a control that can't take it
DEFORMERS_COLLECTION: str = "Deformers"
MAPPABLES_COLLECTION: str = "Mappables"
INTERNALS_COLLECTION: str = "Internals"
CONTROLS_COLLECTION: str = "Controls"
BONE_CATEGORIES: tuple[str, ...] = (
    DEFORMERS_COLLECTION,
    MAPPABLES_COLLECTION,
    INTERNALS_COLLECTION,
    CONTROLS_COLLECTION,
)
GUIDE_SUFFIX: str = (
    "_Guide"  # unselectable bones that only draw, shown and hidden with the controls
)
ROOT_CONTROL: str = "Root_Control"
FINGER_WORDS: dict[str, str] = {
    "thumb": "Thumb",
    "index": "Finger1",
    "middle": "Finger2",
    "ring": "Finger3",
    "pinky": "Finger4",
}
CONTROL_RIG_CONSTRAINT_NAME: str = "Control Rig"
# The systems rigorous classified, as JSON, apart from the older name-parsed ones under yello_systems.
SYSTEMS_PROPERTY_NAME: str = "rigorous_systems"
CONTROL_RIG_CONTAINER_PROPERTY_NAME: str = "yello_control_rig_container"

BUILD_MODE_STRICT: str = "STRICT"
BUILD_MODE_LOOSE: str = "LOOSE"


PELVIS_DOWN_MAX_ANGLE: float = 45.0
FOOT_HORIZONTAL_MAX_ANGLE: float = 45.0
AIMED_CHILD_MAX_ANGLE: float = 1.0
LENGTH_PROPERTY: str = "length"  # meters along the bone's +Y, from the extras rigorous writes on each glTF node


def apply_stored_lengths(
    edit_bones: bpy.types.ArmatureEditBones, scale: float = 1.0
) -> set[str]:
    """Give each bone carrying rigorous's length that length, keeping its head and direction, `scale` being the armature's world scale, and return their names."""
    stored = set()
    for edit_bone in edit_bones:
        length = edit_bone.get(LENGTH_PROPERTY)
        if isinstance(length, bool) or not isinstance(length, (int, float)):
            continue
        if length <= 0.0:
            continue
        edit_bone.length = length / scale
        stored.add(edit_bone.name)
    return stored


def fit_bone_lengths(
    edit_bones: bpy.types.ArmatureEditBones,
    scale: float = 1.0,
    interpolation: Collection[str] = frozenset(),
) -> int:
    """Give each bone its stored length, else put its tail on the child it points at, never one of the twist, blend or palm bones given, since glTF stores no lengths and IK reaches for the tails."""
    lengths = {edit_bone.name: edit_bone.length for edit_bone in edit_bones}
    stored = apply_stored_lengths(edit_bones, scale)
    fitted = sum(abs(edit_bones[name].length - lengths[name]) > 1e-6 for name in stored)
    for edit_bone in edit_bones:
        if edit_bone.name in stored:
            continue
        direction = edit_bone.tail - edit_bone.head
        if direction.length < 1e-9:
            continue
        aimed = [
            child
            for child in edit_bone.children
            if child.name not in interpolation
            and (child.head - edit_bone.head).length > 1e-6
            and math.degrees(direction.angle(child.head - edit_bone.head))
            < AIMED_CHILD_MAX_ANGLE
        ]
        if not aimed:
            continue
        nearest = min(aimed, key=lambda child: (child.head - edit_bone.head).length)
        if (nearest.head - edit_bone.tail).length > 1e-6:
            edit_bone.tail = nearest.head.copy()
            fitted += 1
    for edit_bone in edit_bones:
        parent = edit_bone.parent
        if edit_bone.children or parent is None or edit_bone.name in stored:
            continue
        if edit_bone.length > 2.0 * parent.length:
            edit_bone.length = 0.5 * parent.length
            fitted += 1
    return fitted


def diagnose_skeleton(
    skeleton: bpy.types.Object, systems: list[SystemDict]
) -> list[str]:
    """Return findings where the skeleton deviates from the orientation the matching build assumes.

    These are the assumptions that, left unchecked, produce a silently broken
    rig: for example the hip control drives the pelvis from a downward
    orientation, so a pelvis that does not point down snaps the rest pose.
    Strict mode reports these and lets the user decide; loose mode reconciles
    the same deviations with offset bones instead.
    """
    findings: list[str] = []
    bones = skeleton.data.bones
    down = mathutils.Vector((0.0, 0.0, -1.0))
    for system in systems:
        system_type = system["type"]
        if system_type == "spine":
            pelvis_name = system.get("pelvis")
            bone = bones.get(pelvis_name) if pelvis_name else None
            if bone is not None:
                direction = bone.tail_local - bone.head_local
                if direction.length > 1e-6:
                    angle = math.degrees(direction.normalized().angle(down))
                    if angle > PELVIS_DOWN_MAX_ANGLE:
                        findings.append(
                            f"Pelvis '{pelvis_name}' points {angle:.0f} degrees from straight down; "
                            "the hip control drives it from a downward orientation, so the rest pose will break."
                        )
        elif system_type == "leg":
            foot_name = system.get("foot")
            bone = bones.get(foot_name) if foot_name else None
            if bone is not None:
                direction = bone.tail_local - bone.head_local
                if direction.length > 1e-6:
                    angle_from_horizontal = math.degrees(
                        math.asin(min(1.0, abs(direction.normalized().z)))
                    )
                    if angle_from_horizontal > FOOT_HORIZONTAL_MAX_ANGLE:
                        findings.append(
                            f"Foot '{foot_name}' is {angle_from_horizontal:.0f} degrees from horizontal; "
                            "the reverse-foot setup assumes a roughly flat foot."
                        )
    return findings


def store_systems(skeleton: bpy.types.Object, systems: list[SystemDict]) -> None:
    """Persist the classified rig systems on the armature data as JSON, so later tools reuse them without classifying again."""
    skeleton.data[SYSTEMS_PROPERTY_NAME] = json.dumps(systems)
    skeleton.data.pop("yello_systems", None)


def load_systems(skeleton: bpy.types.Object) -> list[SystemDict] | None:
    """Return the rig systems previously stored on the armature, or None."""
    raw = skeleton.data.get(SYSTEMS_PROPERTY_NAME)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def extract_bone_names(systems: list[SystemDict]) -> set[str]:
    """Return the flat set of all deform bone names referenced by systems."""
    names = set()
    for system in systems:
        system_type = system["type"]
        if system_type == "spine":
            if system.get("pelvis"):
                names.add(system["pelvis"])
            names.update(system.get("vertebrae") or [])
        elif system_type == "arm":
            for key in ("shoulder", "upper_arm", "forearm", "hand"):
                if system.get(key):
                    names.add(system[key])
        elif system_type == "leg":
            for key in ("upper_leg", "lower_leg", "foot", "toe"):
                if system.get(key):
                    names.add(system[key])
        elif system_type == "head":
            for key in ("neck", "head"):
                if system.get(key):
                    names.add(system[key])
        elif system_type in ("finger", "chain"):
            names.update(system.get("chain") or [])
        elif system_type == "misc":
            names.update(part["bone"] for part in system.get("parts") or [])
    return names


def get_or_create_control_rig_container(
    skeleton: bpy.types.Object, role: str
) -> bpy.types.Object:
    """Return or create the skeleton's child Empty grouping its control rig objects of a role."""
    for child in skeleton.children:
        if child.get(CONTROL_RIG_CONTAINER_PROPERTY_NAME) == role:
            return child
    container = bpy.data.objects.new(f"{skeleton.name}_{role}", None)
    container[CONTROL_RIG_CONTAINER_PROPERTY_NAME] = role
    container.empty_display_type = "PLAIN_AXES"
    container.empty_display_size = 0.0
    for col in skeleton.users_collection:
        col.objects.link(container)
    container.parent = skeleton
    return container


def parent_to_control_rig(obj: bpy.types.Object, container: bpy.types.Object) -> None:
    """Link obj to the container's collections, parent it, and hide it from the viewport."""
    for col in container.users_collection:
        if obj.name not in col.objects:
            col.objects.link(obj)
    obj.parent = container
    obj.hide_viewport = True


def _calc_pole_pos(
    upper_head: mathutils.Vector,
    upper_tail: mathutils.Vector,
    lower_tail: mathutils.Vector,
) -> mathutils.Vector:
    """Calculate the knee/elbow pole target position.

    Places the pole at the knee joint, offset along the flipped bisector of the
    thigh/calf angle. The bisector of (v_to_hip + v_to_ankle) points into the
    concave side of the bend; flipping it gives the convex side the knee sticks
    out toward. Falls back to a world-forward projection for a straight leg.
    """
    knee = upper_tail
    v_to_hip = (upper_head - knee).normalized()
    v_to_ankle = (lower_tail - knee).normalized()
    bisector = v_to_hip + v_to_ankle
    dist = (upper_tail - upper_head).length

    if bisector.length > 1e-4:
        pole_dir = -bisector.normalized()
    else:
        leg_axis = (lower_tail - upper_head).normalized()
        world_fwd = mathutils.Vector((0.0, 1.0, 0.0))
        pole_dir = world_fwd - world_fwd.dot(leg_axis) * leg_axis
        if pole_dir.length < 1e-4:
            pole_dir = mathutils.Vector((1.0, 0.0, 0.0))
        else:
            pole_dir = pole_dir.normalized()

    return knee + pole_dir * dist


def _new_edit_bone(
    edit_bones: bpy.types.ArmatureEditBones,
    name: str,
    head: mathutils.Vector,
    tail: mathutils.Vector,
    roll: float,
    parent: bpy.types.EditBone | None = None,
    connect: bool = False,
) -> bpy.types.EditBone:
    edit_bone = edit_bones.new(name)
    edit_bone.head, edit_bone.tail, edit_bone.roll, edit_bone.use_deform = (
        head,
        tail,
        roll,
        False,
    )
    if parent:
        edit_bone.parent = parent
        edit_bone.use_connect = connect
    return edit_bone


def _new_control_bone(
    edit_bones: bpy.types.ArmatureEditBones,
    name: str,
    bone: dict[str, Any],
    parent: bpy.types.EditBone | None = None,
    connect: bool = False,
) -> bpy.types.EditBone:
    """Create a control in the frame of the deform bone it moves, so the bone can follow it without a driver between them."""
    return _new_edit_bone(
        edit_bones, name, bone["head"], bone["tail"], bone["roll"], parent, connect
    )


def _square_to_midline(edit_bone: bpy.types.EditBone) -> None:
    """Move a control onto X = 0 and roll its X axis square to the midline on the side it leans, so its shape mirrors onto itself."""
    found = midline_axes(edit_bone.head, edit_bone.tail, edit_bone.z_axis)
    if found is None:
        return
    head, tail, z_axis = found
    edit_bone.head = mathutils.Vector(head)
    edit_bone.tail = mathutils.Vector(tail)
    edit_bone.align_roll(mathutils.Vector(z_axis))


def shown_with_controls(bone_name: str) -> bool:
    """Return whether a bone is shown and hidden along with the control rig's controls."""
    return CONTROL_SUFFIX in bone_name or GUIDE_SUFFIX in bone_name


def pole_guide_name(side: str) -> str:
    """Return the name of the bone drawing a line from a knee to its pole control."""
    return f"Leg_Pole{GUIDE_SUFFIX}_{side}"


def in_collection(bone: bpy.types.Bone | bpy.types.EditBone, name: str) -> bool:
    """Return whether a bone belongs to the named bone collection."""
    return any(collection.name == name for collection in bone.collections)


def is_internal(bone: bpy.types.Bone | bpy.types.EditBone) -> bool:
    """Return whether a bone is one of the control rig's hidden bones, carrying the controls' motion to the skeleton."""
    # Rigs built before the Internals collection named these bones `_Driver`.
    return in_collection(bone, INTERNALS_COLLECTION) or "_Driver" in bone.name


def is_rig_bone(bone: bpy.types.Bone | bpy.types.EditBone) -> bool:
    """Return whether a bone belongs to the control rig rather than the skeleton."""
    return shown_with_controls(bone.name) or is_internal(bone)


def offset_name(bone_name: str) -> str:
    """Return the internal bone holding a deform bone's frame under its control, `Arm_Upper_Offset_L` for `Arm_Upper_L`."""
    base, side = re.match(r"^(.*?)(_[LR])?$", bone_name).groups()
    return f"{base}_{OFFSET_WORD}{side or ''}"


def ankle_name(side: str) -> str:
    """Return the internal bone a leg's IK reaches for, in its foot's frame."""
    return f"Leg_Ankle_{side}"


def pole_space_name(side: str) -> str:
    """Return the internal bone a knee's pole control hangs from, following the root or the foot."""
    return f"Leg_Pole_{side}"


class LegInternal(Enum):
    """A leg's internal bones: its hip joint, and the ankle held within reach that its foot hangs from."""

    SOCKET = "Socket"
    REACH = "Reach"
    HANG = "Hang"


def leg_internal_name(part: LegInternal, side: str) -> str:
    """Return the name of one of a leg's internal bones."""
    return f"Leg_{part.value}_{side}"


LEG_STRETCH_PROPERTY: str = "Stretch"
SQUASH_PROPERTY: str = "Squash"
LEG_HANG_PROPERTY: str = "Hang"
FOLLOW_PROPERTY: str = "Follow"


def _connected(head: mathutils.Vector, parent_tail: mathutils.Vector) -> bool:
    return (head - parent_tail).length < 1e-4


def _side_color(side: str) -> tuple[float, float, float]:
    """Return the bone color for a given side: left=yellow, right=green, center=purple."""
    if side == "L":
        return dracula.YELLOW
    if side == "R":
        return dracula.GREEN
    return dracula.PURPLE


def _bone_color(
    pose_bone: bpy.types.PoseBone, color: tuple[float, float, float]
) -> None:
    pose_bone.color.palette = "CUSTOM"
    pose_bone.color.custom.normal = color
    pose_bone.color.custom.select = tuple(min(1.0, c + 0.2) for c in color)
    pose_bone.color.custom.active = (1.0, 1.0, 1.0)


def _assign_shape(
    pose_bone: bpy.types.PoseBone,
    shape: bpy.types.Object,
    scale: float | tuple[float, float, float] = 1.0,
) -> None:
    """Assign a custom shape to a pose bone.

    scale can be a float for uniform scaling or a (x, y, z) tuple for per-axis scaling.
    Scale to Bone Length is always disabled since adaptive scaling handles display size.
    """
    pose_bone.custom_shape = shape
    pose_bone.use_custom_shape_bone_size = False
    if isinstance(scale, (int, float)):
        pose_bone.custom_shape_scale_xyz = (scale, scale, scale)
    else:
        pose_bone.custom_shape_scale_xyz = scale
    pose_bone.custom_shape_wire_width = 3.0


def _finger_control_name(system: SystemDict, index: int) -> str:
    """Return a finger joint's control name, numbered by role so actions transfer between hands."""
    word = FINGER_WORDS.get(system["name"], system["name"].capitalize())
    return f"Arm_Hand_{word}_Joint{index + 1}{CONTROL_SUFFIX}_{system['side']}"


def _build_spine_system(
    edit_bones: bpy.types.ArmatureEditBones,
    system: SystemDict,
    bone_data: BoneDataDict,
    root_edit_bone: bpy.types.EditBone,
) -> tuple[
    bpy.types.EditBone | None, bpy.types.EditBone, dict[str, bpy.types.EditBone]
]:
    """Build Pelvis, Hips and Chest controls and return (hips, chest, deform_to_control)."""
    deform_to_control = {}
    pelvis_edit_bone = None
    hips_edit_bone = None

    if system.get("pelvis") and system["pelvis"] in bone_data:
        bone = bone_data[system["pelvis"]]
        bone_len = (bone["tail"] - bone["head"]).length

        pelvis_base = mathutils.Vector((0.0, bone["head"].y, bone["head"].z))
        bone_length = max(bone_len, 0.05)
        pelvis_edit_bone = _new_edit_bone(
            edit_bones,
            "Spine_Pelvis_Control",
            pelvis_base,
            pelvis_base + mathutils.Vector((0.0, 0.0, bone_length)),
            0.0,
            root_edit_bone,
            False,
        )
        hips_edit_bone = _new_control_bone(
            edit_bones, "Spine_Hips_Control", bone, pelvis_edit_bone
        )
        _square_to_midline(hips_edit_bone)
        deform_to_control[system["pelvis"]] = pelvis_edit_bone

    chain = [n for n in (system.get("vertebrae") or []) if n in bone_data]
    chest_edit_bone = hips_edit_bone or pelvis_edit_bone or root_edit_bone

    if chain:
        chest_edit_bone = _new_control_bone(
            edit_bones,
            "Spine_Chest_Control",
            bone_data[chain[-1]],
            pelvis_edit_bone or root_edit_bone,
        )
        _square_to_midline(chest_edit_bone)

    return hips_edit_bone, chest_edit_bone, deform_to_control


def _build_arm_system(
    edit_bones: bpy.types.ArmatureEditBones,
    system: SystemDict,
    bone_data: BoneDataDict,
    parent_edit_bone: bpy.types.EditBone,
    deform_to_control: dict[str, bpy.types.EditBone],
) -> None:
    """Build arm FK control bones and register them in deform_to_control for finger parenting."""
    side = system["side"]
    arm_root = parent_edit_bone

    if system.get("shoulder") and system["shoulder"] in bone_data:
        shoulder_edit_bone = _new_control_bone(
            edit_bones,
            f"Arm_Shoulder_Control_{side}",
            bone_data[system["shoulder"]],
            parent_edit_bone,
        )
        deform_to_control[system["shoulder"]] = shoulder_edit_bone
        arm_root = shoulder_edit_bone

    upper_arm_bone = bone_data[system["upper_arm"]]
    upper_arm_edit_bone = _new_control_bone(
        edit_bones,
        f"Arm_Upper_Control_{side}",
        upper_arm_bone,
        arm_root,
    )
    deform_to_control[system["upper_arm"]] = upper_arm_edit_bone

    forearm_bone = bone_data[system["forearm"]]
    forearm_edit_bone = _new_control_bone(
        edit_bones,
        f"Arm_Lower_Control_{side}",
        forearm_bone,
        upper_arm_edit_bone,
        _connected(forearm_bone["head"], upper_arm_bone["tail"]),
    )
    deform_to_control[system["forearm"]] = forearm_edit_bone

    hand_bone = bone_data[system["hand"]]
    hand_edit_bone = _new_control_bone(
        edit_bones,
        f"Arm_Hand_Control_{side}",
        hand_bone,
        forearm_edit_bone,
        _connected(hand_bone["head"], forearm_bone["tail"]),
    )
    deform_to_control[system["hand"]] = hand_edit_bone


def _build_leg_system(
    edit_bones: bpy.types.ArmatureEditBones,
    system: SystemDict,
    bone_data: BoneDataDict,
    parent_edit_bone: bpy.types.EditBone,
) -> None:
    """Build leg IK control bones with a reverse-foot roll pivot chain.

    Leg_Foot (master) is parented to Root, and the pole hangs from Leg_Pole, which follows Root, the foot or a blend of them.
    The foot pivots hang from Leg_Foot through Leg_Reach and Leg_Hang, which hold
    the ankle within the leg's reach and turn the foot down once it lifts.
    The reverse foot pivot chain ends at Leg_Ankle, the leg's IK target in the foot's frame,
    which bends the deform thigh and shin.
    """
    side = system["side"]
    root_edit_bone = edit_bones.get(ROOT_CONTROL)
    upper_leg_bone = bone_data[system["upper_leg"]]
    lower_leg_bone = bone_data[system["lower_leg"]]
    foot_bone = bone_data[system["foot"]]
    has_toe = system.get("toe") and system["toe"] in bone_data
    toe_bone = bone_data[system["toe"]] if has_toe else None

    foot_len = (foot_bone["tail"] - foot_bone["head"]).length
    ball_pos = toe_bone["head"] if has_toe else foot_bone["tail"]
    pivot_up = mathutils.Vector((0.0, 0.0, max(foot_len * 0.15, 0.05)))

    foot_dir = (foot_bone["tail"] - foot_bone["head"]).normalized()
    foot_dir_horiz = mathutils.Vector((foot_dir.x, foot_dir.y, 0.0))
    if foot_dir_horiz.length > 1e-4:
        foot_dir_horiz = foot_dir_horiz.normalized()
    else:
        foot_dir_horiz = mathutils.Vector((0.0, 1.0, 0.0))
    foot_horiz_tail = foot_bone["head"] - foot_dir_horiz * foot_len
    leg_target_edit_bone = _new_edit_bone(
        edit_bones,
        f"Leg_Foot_Control_{side}",
        foot_bone["head"],
        foot_horiz_tail,
        0.0,
        root_edit_bone,
    )
    reach_edit_bone = _new_edit_bone(
        edit_bones,
        leg_internal_name(LegInternal.REACH, side),
        foot_bone["head"],
        foot_horiz_tail,
        0.0,
        leg_target_edit_bone,
    )
    hang_edit_bone = _new_edit_bone(
        edit_bones,
        leg_internal_name(LegInternal.HANG, side),
        foot_bone["head"],
        foot_horiz_tail,
        0.0,
        reach_edit_bone,
    )
    ball_edit_bone = _new_edit_bone(
        edit_bones,
        f"Leg_Roll_Control_{side}",
        ball_pos,
        ball_pos + pivot_up,
        0.0,
        hang_edit_bone,
    )
    _new_control_bone(edit_bones, ankle_name(side), foot_bone, ball_edit_bone)

    if has_toe:
        _new_control_bone(
            edit_bones, f"Leg_Ball_Control_{side}", toe_bone, hang_edit_bone
        )

    deform_upper_edit_bone = edit_bones.get(system["upper_leg"])
    _new_edit_bone(
        edit_bones,
        leg_internal_name(LegInternal.SOCKET, side),
        upper_leg_bone["head"],
        upper_leg_bone["tail"],
        upper_leg_bone["roll"],
        (deform_upper_edit_bone.parent if deform_upper_edit_bone else None)
        or root_edit_bone,
    )

    pole = _calc_pole_pos(
        upper_leg_bone["head"], upper_leg_bone["tail"], lower_leg_bone["tail"]
    )
    pole_name = f"Leg_Pole_Control_{side}"
    pole_parent = _new_edit_bone(
        edit_bones,
        pole_space_name(side),
        pole,
        pole + mathutils.Vector((0.0, 0.01, 0.0)),
        0.0,
    )
    _new_edit_bone(
        edit_bones,
        pole_name,
        pole,
        pole + mathutils.Vector((0.0, 0.05, 0.0)),
        0.0,
        pole_parent,
    )
    _new_edit_bone(
        edit_bones,
        pole_guide_name(side),
        lower_leg_bone["head"],
        pole,
        0.0,
        root_edit_bone,
    )


def _build_head_system(
    edit_bones: bpy.types.ArmatureEditBones,
    system: SystemDict,
    bone_data: BoneDataDict,
    parent_edit_bone: bpy.types.EditBone,
) -> None:
    """Build the head control, which the neck reaches for."""
    if system["head"] in bone_data:
        head_edit_bone = _new_control_bone(
            edit_bones,
            "Head_Control",
            bone_data[system["head"]],
            parent_edit_bone,
        )
        _square_to_midline(head_edit_bone)


def _build_finger_system(
    edit_bones: bpy.types.ArmatureEditBones,
    system: SystemDict,
    bone_data: BoneDataDict,
    parent_edit_bone: bpy.types.EditBone,
) -> None:
    """Build finger FK control bones with consistent role-based names."""
    prev_edit_bone, prev_bone = parent_edit_bone, None
    for i, bone_name in enumerate(system.get("chain") or []):
        if bone_name not in bone_data:
            continue
        bone = bone_data[bone_name]
        control_edit_bone = _new_control_bone(
            edit_bones,
            _finger_control_name(system, i),
            bone,
            prev_edit_bone,
            prev_bone is not None and _connected(bone["head"], prev_bone["tail"]),
        )
        prev_edit_bone, prev_bone = control_edit_bone, bone


def _build_chain_system(
    edit_bones: bpy.types.ArmatureEditBones,
    system: SystemDict,
    bone_data: BoneDataDict,
) -> None:
    """Build a chain's FK controls, one per joint each hanging from the one before, squared to the midline when the chain lies on it."""
    chain = [name for name in system.get("chain") or [] if name in bone_data]
    if not chain:
        return
    midline = not system.get("side") and all(
        on_midline(
            bone_data[name]["head"],
            bone_data[name]["tail"],
            0.5 * (bone_data[name]["tail"] - bone_data[name]["head"]).length,
        )
        for name in chain
    )
    previous_edit_bone, previous_bone = None, None
    for bone_name in chain:
        bone = bone_data[bone_name]
        edit_bone = _new_control_bone(
            edit_bones,
            chain_control_name(bone_name),
            bone,
            previous_edit_bone,
            previous_bone is not None
            and _connected(bone["head"], previous_bone["tail"]),
        )
        if midline:
            _square_to_midline(edit_bone)
        previous_edit_bone, previous_bone = edit_bone, bone


def _followed_bones(system: SystemDict) -> list[tuple[str, str]]:
    """Return (control, deform bone) pairs for the controls built along a system's deform bones."""
    system_type = system.get("type")
    side = system.get("side", "L")
    pairs = []
    if system_type == "spine":
        vertebrae = system.get("vertebrae") or []
        pairs = [("Spine_Chest_Control", vertebrae[-1] if vertebrae else None)]
    elif system_type == "arm":
        pairs = [
            (f"Arm_Shoulder_Control_{side}", system.get("shoulder")),
            (f"Arm_Upper_Control_{side}", system.get("upper_arm")),
            (f"Arm_Lower_Control_{side}", system.get("forearm")),
            (f"Arm_Hand_Control_{side}", system.get("hand")),
        ]
    elif system_type == "leg":
        pairs = [
            (ankle_name(side), system.get("foot")),
            (f"Leg_Ball_Control_{side}", system.get("toe")),
        ]
    elif system_type == "head":
        pairs = [
            ("Head_Control", system.get("head")),
        ]
    elif system_type == "finger":
        pairs = [
            (_finger_control_name(system, i), bone_name)
            for i, bone_name in enumerate(system.get("chain") or [])
        ]
    elif system_type == "chain":
        pairs = [
            (chain_control_name(bone_name), bone_name)
            for bone_name in system.get("chain") or []
        ]
    return [(control, bone) for control, bone in pairs if bone]


def _palms(systems: list[SystemDict]) -> list[tuple[str, str, str]]:
    """Return (palm, first joint, first control) for every digit rigorous gives a palm."""
    return [
        (entry["bone"], entry["follows"], _finger_control_name(system, 0))
        for system in systems
        if system.get("type") == "finger"
        for entry in system.get("interpolation") or []
        if entry["type"] == "palm"
    ]


def interpolation_bones(systems: list[SystemDict]) -> dict[str, SystemDict]:
    """Return each twist, blend and palm bone the systems list by name, a hand's or foot's blend marked as its limb's end."""
    found = {}
    for system in systems:
        ends = {system.get("hand"), system.get("foot")} - {None}
        for entry in system.get("interpolation") or []:
            end = entry["type"] == "blend" and entry["owner"] in ends
            found[entry["bone"]] = {**entry, "end": end}
    return found


def unmapped_bones(bones: Sequence, systems: list[SystemDict] | None) -> set[str]:
    """Return the bones retargeting never maps, the twist, blend, palm and Misc bones, with any end joint left under one."""
    systems = systems or []
    unmapped = set(interpolation_bones(systems)) | misc_bones(systems)
    claimed = extract_bone_names(systems)
    for bone in bones:
        if (
            bone.parent is not None
            and bone.parent.name in unmapped
            and not bone.children
            and bone.name not in claimed
            and not is_rig_bone(bone)
        ):
            unmapped.add(bone.name)
    return unmapped


def misc_bones(systems: list[SystemDict]) -> set[str]:
    """Return the bones of the Misc system's parts."""
    return {
        part["bone"]
        for system in systems
        if system.get("type") == "misc"
        for part in system.get("parts") or []
    }


def buildable(systems: list[SystemDict]) -> list[SystemDict]:
    """Return the systems with each Misc part as a chain of one joint, which is how its control is built."""
    built = []
    for system in systems:
        if system.get("type") != "misc":
            built.append(system)
            continue
        built.extend(
            {
                "type": "chain",
                "side": part.get("side"),
                "parent": part.get("parent"),
                "chain": [part["bone"]],
            }
            for part in system.get("parts") or []
        )
    return built


def blend_internal_names(blend: str) -> tuple[str, str]:
    """Return the internal bones that turn a wrist or ankle blend about its limb, the pivot it copies and the one the pivot aims at."""
    base, side = re.match(r"^(.*?)(_[LR])?$", blend).groups()
    return f"{base}_Pivot{side or ''}", f"{base}_Aim{side or ''}"


def chain_control_name(bone_name: str) -> str:
    """Return the control of a chain's joint or a Misc part, `Misc_Pocket_Control_L` for `Misc_Pocket_L`."""
    base, side = re.match(r"^(.*?)(_[LR])?$", bone_name).groups()
    return f"{base}{CONTROL_SUFFIX}{side or ''}"


def _followed(
    name: str, parents: dict[str, str | None], interpolation: dict[str, SystemDict]
) -> str | None:
    """Return the bone a twist or blend bone belongs to, else the bone's parent."""
    entry = interpolation.get(name)
    if entry and entry["type"] != "palm" and entry["owner"] in parents:
        return entry["owner"]
    return parents.get(name)


def followed_limb(
    name: str | None,
    parents: dict[str, str | None],
    interpolation: dict[str, SystemDict],
) -> str | None:
    """Return the bone a bone moves with, the one a twist or blend bone belongs to and the hand a palm hangs from, or the bone itself."""
    seen = set()
    while name is not None and name in interpolation and name not in seen:
        seen.add(name)
        name = _followed(name, parents, interpolation)
    return name


def _anchor(
    name: str,
    parents: dict[str, str | None],
    claimed: set[str],
    interpolation: dict[str, SystemDict],
) -> str | None:
    """Return the claimed bone an unclaimed bone's skin goes with, reached through the bones each one follows."""
    seen = set()
    while name is not None and name not in claimed and name not in seen:
        seen.add(name)
        name = _followed(name, parents, interpolation)
    return name


def owned_bones(
    bone_name: str,
    parents: dict[str, str | None],
    claimed: set[str],
    interpolation: dict[str, SystemDict],
) -> set[str]:
    """Return the bone and the bones no system claims whose skin goes with it, never reaching past another claimed bone."""
    if bone_name not in parents:
        return set()
    claimed = set(claimed) | {bone_name}
    return {bone_name} | {
        name
        for name in parents
        if name not in claimed
        and _anchor(name, parents, claimed, interpolation) == bone_name
    }


def midline_axes(
    head: Sequence[float],
    tail: Sequence[float],
    z_axis: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return a midline control's head, tail and Z axis on X = 0, its X axis to the character's left or, given its Z axis, square to the midline on the side it leans, or None for a bone across the midline."""
    head = np.array(head, dtype=float)
    tail = np.array(tail, dtype=float)
    head[0] = tail[0] = 0.0
    along = tail - head
    if np.linalg.norm(along) < 1e-6:
        return None
    squared = np.cross((1.0, 0.0, 0.0), along)
    squared /= np.linalg.norm(squared)
    if z_axis is not None and float(np.dot(squared, z_axis)) < 0.0:
        squared = -squared
    return head, tail, squared


def on_midline(head: Sequence[float], tail: Sequence[float], tolerance: float) -> bool:
    """Return whether a bone lies within the tolerance of X = 0 at both ends."""
    return abs(head[0]) <= tolerance and abs(tail[0]) <= tolerance


def _driven_deform_bones(systems: list[SystemDict]) -> dict[str, str]:
    """Return each control mapped to the deform bone it drives through Copy Transforms."""
    systems = buildable(systems)
    driven = {}
    for system in systems:
        if system["type"] == "spine":
            if system.get("pelvis"):
                driven["Spine_Hips_Control"] = system["pelvis"]
        else:
            driven.update(_followed_bones(system))
    return driven


def build_control_bones(
    armature_data: bpy.types.Armature,
    systems: list[SystemDict],
    bone_data: BoneDataDict,
    mode: str = BUILD_MODE_STRICT,
) -> None:
    """Build the controls in their deform bones' frames, bridge a control that can't take its bone's frame with the bone's own roll (strict) or a driver (loose), end each palm on its digit and lay each wrist and ankle blend's hidden bones along its limb."""
    systems = buildable(systems)
    edit_bones = armature_data.edit_bones
    root_edit_bone = _new_edit_bone(
        edit_bones,
        ROOT_CONTROL,
        mathutils.Vector((0.0, 0.0, 0.0)),
        mathutils.Vector((0.0, 0.1, 0.0)),
        0.0,
    )

    hips_edit_bone = None
    chest_edit_bone = root_edit_bone
    deform_to_control = {}

    for system in systems:
        if system["type"] == "spine":
            hips_edit_bone, chest_edit_bone, deform_to_control = _build_spine_system(
                edit_bones, system, bone_data, root_edit_bone
            )
            break

    for system in systems:
        system_type = system["type"]
        if system_type == "arm":
            _build_arm_system(
                edit_bones, system, bone_data, chest_edit_bone, deform_to_control
            )
        elif system_type == "leg":
            parent_edit_bone = (
                hips_edit_bone
                or deform_to_control.get(system.get("parent"))
                or chest_edit_bone
            )
            _build_leg_system(edit_bones, system, bone_data, parent_edit_bone)
        elif system_type == "head":
            _build_head_system(edit_bones, system, bone_data, chest_edit_bone)

    for system in systems:
        if system["type"] == "finger":
            parent_edit_bone = (
                deform_to_control.get(system.get("parent")) or chest_edit_bone
            )
            _build_finger_system(edit_bones, system, bone_data, parent_edit_bone)
        elif system["type"] == "chain":
            _build_chain_system(edit_bones, system, bone_data)
    _parent_chains(edit_bones, systems, root_edit_bone)

    for control_name, deform_name in _driven_deform_bones(systems).items():
        control_edit_bone = edit_bones.get(control_name)
        deform_edit_bone = edit_bones.get(deform_name)
        if control_edit_bone is None or deform_edit_bone is None:
            continue
        if _in_its_frame(control_edit_bone, deform_edit_bone):
            continue
        if mode == BUILD_MODE_LOOSE or not _on_its_bone(
            control_edit_bone, deform_edit_bone
        ):
            _new_edit_bone(
                edit_bones,
                offset_name(deform_name),
                deform_edit_bone.head,
                deform_edit_bone.tail,
                deform_edit_bone.roll,
                control_edit_bone,
            )
        else:
            deform_edit_bone.align_roll(control_edit_bone.z_axis)
    for palm, first_joint, _ in _palms(systems):
        palm_edit_bone = edit_bones.get(palm)
        joint_edit_bone = edit_bones.get(first_joint)
        if palm_edit_bone is None or joint_edit_bone is None:
            continue
        z_axis = palm_edit_bone.z_axis.copy()
        palm_edit_bone.tail = joint_edit_bone.head
        palm_edit_bone.align_roll(z_axis)
    for name, entry in interpolation_bones(systems).items():
        end_edit_bone = edit_bones.get(entry["owner"]) if entry["end"] else None
        limb_edit_bone = end_edit_bone.parent if end_edit_bone else None
        if limb_edit_bone is None or name not in edit_bones:
            continue
        limb = end_edit_bone.head - limb_edit_bone.head
        if limb.length < 1e-6:
            continue
        tail = end_edit_bone.head + limb.normalized() * edit_bones[name].length
        for driver, parent_edit_bone in zip(
            blend_internal_names(name), (limb_edit_bone, end_edit_bone)
        ):
            _new_edit_bone(
                edit_bones, driver, end_edit_bone.head, tail, 0.0, parent_edit_bone
            ).align_roll(limb_edit_bone.z_axis)


def _on_its_bone(
    control_edit_bone: bpy.types.EditBone, deform_edit_bone: bpy.types.EditBone
) -> bool:
    """Return whether a control lies along the deform bone it drives, so the bone can take its frame without moving."""
    return (control_edit_bone.head - deform_edit_bone.head).length < 1e-6 and (
        control_edit_bone.y_axis.angle(deform_edit_bone.y_axis, math.pi) < 1e-4
    )


def _in_its_frame(
    control_edit_bone: bpy.types.EditBone, deform_edit_bone: bpy.types.EditBone
) -> bool:
    """Return whether a control has the frame of the deform bone it drives, so the bone can copy it directly."""
    return _on_its_bone(control_edit_bone, deform_edit_bone) and (
        control_edit_bone.z_axis.angle(deform_edit_bone.z_axis, math.pi) < 1e-4
    )


def _parent_chains(
    edit_bones: bpy.types.ArmatureEditBones,
    systems: list[SystemDict],
    root_edit_bone: bpy.types.EditBone,
) -> None:
    """Hang each chain's first control from the control that moves the bone the chain hangs from, the limb a twist or blend bone follows, else from that bone."""
    systems = buildable(systems)
    parents = {
        edit_bone.name: edit_bone.parent.name if edit_bone.parent else None
        for edit_bone in edit_bones
    }
    controls = {
        deform: control for control, deform in _driven_deform_bones(systems).items()
    }
    interpolation = interpolation_bones(systems)
    for system in systems:
        chain = system.get("chain") or []
        if system["type"] != "chain" or not chain:
            continue
        first = edit_bones.get(chain_control_name(chain[0]))
        if first is None:
            continue
        limb = followed_limb(system.get("parent"), parents, interpolation)
        parent = edit_bones.get(controls.get(limb) or limb or "")
        first.parent = parent or root_edit_bone
        first.use_connect = False


def collect_hitbox_bone_names(skeleton: bpy.types.Object) -> list[str]:
    """Return deform bone names containing 'hitbox' (case-insensitive), excluding control bones."""
    return [
        bone.name
        for bone in skeleton.data.bones
        if "hitbox" in bone.name.lower() and CONTROL_SUFFIX not in bone.name
    ]


def hitbox_control_name(bone_name: str) -> str:
    """Return the control bone name for a given hitbox deform bone, Control before its side."""
    match = re.match(r"^(.*?)([._][LRlr])$", bone_name)
    if match:
        return f"{match[1]}{CONTROL_SUFFIX}{match[2]}"
    return f"{bone_name}{CONTROL_SUFFIX}"


def build_hitbox_control_bones(
    armature_data: bpy.types.Armature,
    hitbox_bone_data: BoneDataDict,
) -> None:
    """Create a Hitbox control bone for each hitbox bone, parented to Root_Control."""
    edit_bones = armature_data.edit_bones
    world_edit_bone = edit_bones.get(ROOT_CONTROL)
    for bone_name, bone in hitbox_bone_data.items():
        _new_edit_bone(
            edit_bones,
            hitbox_control_name(bone_name),
            bone["head"],
            bone["tail"],
            bone["roll"],
            world_edit_bone,
            False,
        )


HITBOX_CONTROL_DISPLAY_SIZE: float = 0.1


def setup_hitbox_controls_pose(
    skeleton: bpy.types.Object,
    hitbox_bone_names: list[str],
    shape: bpy.types.Object | None,
) -> None:
    """Assign the hitbox shape at a fixed display size and Dracula pink color.

    The shape is normalized against its own bounding box so the control always
    displays at HITBOX_CONTROL_DISPLAY_SIZE regardless of authored shape size.
    """
    pose_bones = skeleton.pose.bones
    shape_half_extent = compute_shape_perpendicular_half_extent(shape)
    scale = (HITBOX_CONTROL_DISPLAY_SIZE / 2.0) / shape_half_extent
    for bone_name in hitbox_bone_names:
        control_name = hitbox_control_name(bone_name)
        if control_name not in pose_bones:
            continue
        if shape is not None:
            _assign_shape(pose_bones[control_name], shape, scale)
        _bone_color(pose_bones[control_name], dracula.PINK)


def wire_hitbox_constraints(
    skeleton: bpy.types.Object,
    hitbox_bone_names: list[str],
) -> None:
    """Add Copy Transforms constraints from each hitbox deform bone to its control."""
    for bone_name in hitbox_bone_names:
        _add_copy_transforms(skeleton, bone_name, hitbox_control_name(bone_name))


HITBOX_TOGGLE_PROPERTY_NAME: str = "Show Hitbox Control"


def setup_hitbox_visibility_toggle(
    skeleton: bpy.types.Object,
    hitbox_bone_names: list[str],
) -> None:
    """Expose a 'Show Hitbox Control' checkbox on Root_Control and drive hitbox control visibility from it."""
    pose_bones = skeleton.pose.bones
    world_control = pose_bones.get(ROOT_CONTROL)
    if world_control is None or not hitbox_bone_names:
        return
    world_control[HITBOX_TOGGLE_PROPERTY_NAME] = True
    world_control.id_properties_ui(HITBOX_TOGGLE_PROPERTY_NAME).update(
        description="Show hitbox control bones",
        default=True,
    )
    data_path = f'pose.bones["{ROOT_CONTROL}"]["{HITBOX_TOGGLE_PROPERTY_NAME}"]'
    for bone_name in hitbox_bone_names:
        control_name = hitbox_control_name(bone_name)
        control_bone = skeleton.data.bones.get(control_name)
        if control_bone is None:
            continue
        control_bone.driver_remove("hide")
        fcurve = control_bone.driver_add("hide")
        driver = fcurve.driver
        driver.type = "SCRIPTED"
        variable = driver.variables.new()
        variable.name = "show"
        variable.type = "SINGLE_PROP"
        target = variable.targets[0]
        target.id_type = "OBJECT"
        target.id = skeleton
        target.data_path = data_path
        driver.expression = "1 - show"


def _setup_spine_pose(
    skeleton: bpy.types.Object,
    system: SystemDict,
    shapes: dict[str, bpy.types.Object | None],
) -> None:
    """Pelvis, hips, and chest as purple circles."""
    pose_bones = skeleton.pose.bones
    pelvis_hips_shape = shapes.get("pelvis_hips") or shapes["circle"]
    pelvis_name = "Spine_Pelvis_Control"
    if pelvis_name in pose_bones:
        _assign_shape(pose_bones[pelvis_name], pelvis_hips_shape, (2.0, 2.0, 2.0))
        _bone_color(pose_bones[pelvis_name], dracula.PURPLE)
    hips_name = "Spine_Hips_Control"
    if hips_name in pose_bones:
        down = pose_bones[hips_name].bone.vector.z < 0.0
        _assign_shape(
            pose_bones[hips_name], pelvis_hips_shape, (3.5, -3.5 if down else 3.5, 3.5)
        )
        _bone_color(pose_bones[hips_name], dracula.PURPLE)
    chest_name = "Spine_Chest_Control"
    if chest_name in pose_bones:
        _assign_shape(
            pose_bones[chest_name], shapes.get("chest") or shapes["circle"], 1.6
        )
        _bone_color(pose_bones[chest_name], dracula.PURPLE)


def _setup_arm_pose(
    skeleton: bpy.types.Object,
    system: SystemDict,
    shapes: dict[str, bpy.types.Object | None],
) -> None:
    """Arm FK bones colored by side: left=yellow, right=green."""
    pose_bones = skeleton.pose.bones
    side = system["side"]
    color = _side_color(side)
    shoulder_name = f"Arm_Shoulder_Control_{side}"
    if shoulder_name in pose_bones:
        _assign_shape(
            pose_bones[shoulder_name], shapes.get("arc") or shapes["circle"], 1.2
        )
        _bone_color(pose_bones[shoulder_name], color)
    for name in (
        f"Arm_Upper_Control_{side}",
        f"Arm_Hand_Control_{side}",
    ):
        if name in pose_bones:
            _assign_shape(pose_bones[name], shapes["circle"], 0.4)
            _bone_color(pose_bones[name], color)
    forearm_name = f"Arm_Lower_Control_{side}"
    if forearm_name in pose_bones:
        _assign_shape(pose_bones[forearm_name], shapes["circle"], 0.3)
        _bone_color(pose_bones[forearm_name], color)
    for name in (
        shoulder_name,
        f"Arm_Upper_Control_{side}",
        forearm_name,
        f"Arm_Hand_Control_{side}",
    ):
        if name in pose_bones:
            pose_bones[name].lock_location = (True, True, True)


def _setup_leg_pose(
    skeleton: bpy.types.Object,
    system: SystemDict,
    shapes: dict[str, bpy.types.Object | None],
) -> None:
    """Reverse foot pivot chain, IK leg constraint and knee swivel."""
    pose_bones = skeleton.pose.bones
    side = system["side"]
    color = _side_color(side)

    leg_target_name = f"Leg_Foot_Control_{side}"
    if leg_target_name in pose_bones:
        _assign_shape(
            pose_bones[leg_target_name],
            shapes.get("headphone") or shapes["sphere"],
            0.1,
        )
        _bone_color(pose_bones[leg_target_name], color)
    ball_name = f"Leg_Roll_Control_{side}"
    if ball_name in pose_bones:
        lollipop = shapes.get("lollipop")
        if lollipop is not None:
            _assign_shape(pose_bones[ball_name], lollipop, 0.1)
        else:
            _assign_shape(pose_bones[ball_name], shapes["diamond"], 0.03)
            pose_bones[ball_name].custom_shape_translation = (0.0, 0.1, 0.0)
        _bone_color(pose_bones[ball_name], color)
    toe_name = f"Leg_Ball_Control_{side}"
    if toe_name in pose_bones:
        _assign_shape(
            pose_bones[toe_name], shapes.get("headphone") or shapes["sphere"], 0.06
        )
        _bone_color(pose_bones[toe_name], color)
    leg_pole_name = f"Leg_Pole_Control_{side}"
    if leg_pole_name in pose_bones:
        _assign_shape(
            pose_bones[leg_pole_name], shapes.get("ball") or shapes["sphere"], 0.04
        )
        pose_bones[leg_pole_name].bone.show_wire = False
        _bone_color(pose_bones[leg_pole_name], color)
    guide_name = pole_guide_name(side)
    line = shapes.get("line")
    if guide_name in pose_bones and line is not None and system.get("lower_leg"):
        guide = pose_bones[guide_name]
        guide.custom_shape = line
        guide.use_custom_shape_bone_size = True
        guide.custom_shape_wire_width = 1.0
        guide.bone.hide_select = True
        _bone_color(guide, color)
        knee = guide.constraints.new("COPY_LOCATION")
        knee.name = CONTROL_RIG_CONSTRAINT_NAME
        knee.target = skeleton
        knee.subtarget = system["lower_leg"]
        reach = guide.constraints.new("STRETCH_TO")
        reach.name = f"{CONTROL_RIG_CONSTRAINT_NAME} Pole"
        reach.target = skeleton
        reach.subtarget = leg_pole_name
        reach.volume = "NO_VOLUME"


def _setup_head_pose(
    skeleton: bpy.types.Object, shapes: dict[str, bpy.types.Object | None]
) -> None:
    """The head as a purple headphone, a central control."""
    pose_bones = skeleton.pose.bones
    head_name = "Head_Control"
    if head_name in pose_bones:
        _assign_shape(
            pose_bones[head_name],
            shapes.get("headphone") or shapes["circle"],
            (0.6, 0.8, 0.8),
        )
        _bone_color(pose_bones[head_name], dracula.PURPLE)


def _setup_finger_pose(
    skeleton: bpy.types.Object,
    system: SystemDict,
    shapes: dict[str, bpy.types.Object | None],
) -> None:
    """Finger FK bones colored by side, only a first joint its palm stretches to free to move."""
    pose_bones = skeleton.pose.bones
    color = _side_color(system["side"])
    chain = system.get("chain") or []
    for i in range(len(chain)):
        control_name = _finger_control_name(system, i)
        if control_name in pose_bones:
            _assign_shape(
                pose_bones[control_name], shapes["circle"], 0.5 if i == 0 else 0.3
            )
            _bone_color(pose_bones[control_name], color)
            stretches = i == 0 and any(
                entry["type"] == "palm" and entry["bone"] in pose_bones
                for entry in system.get("interpolation") or []
            )
            pose_bones[control_name].lock_location = (not stretches,) * 3


def _setup_chain_pose(
    skeleton: bpy.types.Object,
    system: SystemDict,
    shapes: dict[str, bpy.types.Object | None],
) -> None:
    """Chain FK bones colored by side, a lone joint as a frame around its accessory and a longer chain as swivels."""
    pose_bones = skeleton.pose.bones
    color = _side_color(system.get("side"))
    chain = system.get("chain") or []
    shape = shapes.get("frame") if len(chain) == 1 else None
    for bone_name in chain:
        control_name = chain_control_name(bone_name)
        if control_name in pose_bones:
            _assign_shape(
                pose_bones[control_name],
                shape or shapes.get("swivel") or shapes["sphere"],
                0.3,
            )
            _bone_color(pose_bones[control_name], color)


def setup_control_rig_pose(
    skeleton: bpy.types.Object,
    systems: list[SystemDict],
    shapes: dict[str, bpy.types.Object | None],
) -> None:
    """Apply custom shapes, colors, and constraints to all control bones."""
    systems = buildable(systems)
    skeleton.data.pose_position = "POSE"
    pose_bones = skeleton.pose.bones
    world_name = ROOT_CONTROL
    if world_name in pose_bones:
        _assign_shape(
            pose_bones[world_name],
            shapes.get("master") or shapes["square"],
            0.5,
        )
        pose_bones[world_name].custom_shape_rotation_euler = (math.pi / 2, 0.0, 0.0)
        _bone_color(pose_bones[world_name], dracula.PURPLE)
    for system in systems:
        system_type = system["type"]
        if system_type == "spine":
            _setup_spine_pose(skeleton, system, shapes)
        elif system_type == "arm":
            _setup_arm_pose(skeleton, system, shapes)
        elif system_type == "leg":
            _setup_leg_pose(skeleton, system, shapes)
        elif system_type == "head":
            _setup_head_pose(skeleton, shapes)
        elif system_type == "finger":
            _setup_finger_pose(skeleton, system, shapes)
        elif system_type == "chain":
            _setup_chain_pose(skeleton, system, shapes)


def get_skinned_meshes(skeleton: bpy.types.Object) -> list[bpy.types.Object]:
    """Return visible mesh objects skinned to skeleton.

    Accepts both modifier-based and parent-based skinning. Hidden meshes
    (e.g. hitbox collision cubes) are excluded so they do not skew adaptive
    control sizing computations.
    """
    bone_names = {bone.name for bone in skeleton.data.bones}
    result = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_viewport:
            continue
        has_armature_modifier = any(
            mod.type == "ARMATURE" and mod.object == skeleton for mod in obj.modifiers
        )
        has_matching_vertex_groups = any(
            vertex_group.name in bone_names for vertex_group in obj.vertex_groups
        )
        if has_armature_modifier or (
            obj.parent == skeleton and has_matching_vertex_groups
        ):
            result.append(obj)
    return result


def compute_mesh_bounding_extents(
    meshes: list[bpy.types.Object],
) -> tuple[float, float, float]:
    """Return the (x, y, z) extents of the combined world-space bounding box of the meshes.

    Each value is the full span on that axis. Returns (1, 1, 1) if no meshes are given.
    """
    minimum = [float("inf")] * 3
    maximum = [float("-inf")] * 3
    found = False
    for mesh_obj in meshes:
        for corner in mesh_obj.bound_box:
            world_corner = mesh_obj.matrix_world @ mathutils.Vector(corner)
            for axis in range(3):
                minimum[axis] = min(minimum[axis], world_corner[axis])
                maximum[axis] = max(maximum[axis], world_corner[axis])
            found = True
    if not found:
        return (1.0, 1.0, 1.0)
    return tuple(max(maximum[axis] - minimum[axis], 0.01) for axis in range(3))


def compute_character_scale(meshes: list[bpy.types.Object]) -> float:
    """Return the combined bounding box height of the given meshes as a scale reference."""
    return compute_mesh_bounding_extents(meshes)[2]


def compute_shape_perpendicular_half_extent(shape: bpy.types.Object | None) -> float:
    """Return the shape's maximum half-extent perpendicular to the bone axis.

    Custom bone shapes are displayed in bone-local space where Y is along the
    bone, so X and Z are perpendicular. Returning the larger of the two
    half-extents lets callers normalize custom_shape_scale_xyz so that any
    authored shape size yields a consistently-sized control.
    """
    if shape is None or shape.type != "MESH" or not shape.data.vertices:
        return 1.0
    min_x = min(vertex.co.x for vertex in shape.data.vertices)
    max_x = max(vertex.co.x for vertex in shape.data.vertices)
    min_z = min(vertex.co.z for vertex in shape.data.vertices)
    max_z = max(vertex.co.z for vertex in shape.data.vertices)
    half_x = (max_x - min_x) / 2.0
    half_z = (max_z - min_z) / 2.0
    return max(max(half_x, half_z), 0.001)


def compute_bone_perpendicular_radius(
    skeleton: bpy.types.Object,
    deform_bone_name: str,
    meshes: list[bpy.types.Object],
    percentile: float = 0.9,
) -> float | None:
    """Compute the display radius for a control bone from its deform bone's weighted vertices.

    Projects all vertices belonging to the deform bone's vertex group onto the plane
    perpendicular to the bone's Y axis at its head, then returns the given percentile
    of those projected distances. Returns None if no qualifying vertices are found.
    """
    bone = skeleton.data.bones.get(deform_bone_name)
    if bone is None:
        return None
    bone_head_world = skeleton.matrix_world @ bone.head_local
    bone_y_world = (
        skeleton.matrix_world.to_3x3()
        @ bone.matrix_local.to_3x3()
        @ mathutils.Vector((0.0, 1.0, 0.0))
    ).normalized()
    radii = []
    for mesh_obj in meshes:
        vertex_group = mesh_obj.vertex_groups.get(deform_bone_name)
        if vertex_group is None:
            continue
        group_index = vertex_group.index
        for vertex in mesh_obj.data.vertices:
            weight = next(
                (group.weight for group in vertex.groups if group.group == group_index),
                0.0,
            )
            if weight < 0.01:
                continue
            vertex_world = mesh_obj.matrix_world @ vertex.co
            to_vertex = vertex_world - bone_head_world
            projected = to_vertex - to_vertex.dot(bone_y_world) * bone_y_world
            radii.append(projected.length)
    if not radii:
        return None
    radii.sort()
    return radii[min(int(len(radii) * percentile), len(radii) - 1)]


CONTROL_FIT_STANDOFF = 1.1  # factor on a fitted control's radii
CONTROL_FIT_GAP = 0.012  # fraction of the character's height added to the radii
CONTROL_FIT_MINIMUM_POINTS = 12
CONTROL_FIT_OWNERSHIP = 0.5  # share of a vertex's weight its control's bones must hold


class Skin(NamedTuple):
    """Rest positions in armature space, edges, faces and per-bone weights of a skeleton's skinned meshes."""

    positions: np.ndarray
    edges: np.ndarray
    corner_edges: np.ndarray
    corner_faces: np.ndarray
    weights: np.ndarray
    columns: dict[str, int]


class ControlShape(Enum):
    """How a control's shape is fitted to the skin."""

    RING = "ring"
    ARC = "arc"
    HEADPHONE = "headphone"
    PLATES = "plates"
    LOLLIPOP = "lollipop"
    SWIVEL = "swivel"
    FRAME = "frame"


class ControlFit(NamedTuple):
    """Where a control is fitted to the skin: planes to try in turn, the bones that own the skin there, and how it may turn."""

    origins: tuple[mathutils.Vector, ...]
    normal: mathutils.Vector
    across: mathutils.Vector
    owners: frozenset[str]
    shape: ControlShape = ControlShape.RING
    turn: bool = True
    factor: float = 1.0
    flatten: float = 1.0  # factor on the shape's extent along the bone
    span: float = 0.0
    mirror: bool = False  # take the nearer of each pair of mirrored directions, so a one-sided accessory does not swell the shape
    lift: float = 0.0  # fraction of the owned skin's reach along the normal the origin rises by, which then sets the span
    symmetric: bool = False  # mirror the skin across X = 0, so a midline control's shape mirrors onto itself
    rivals: tuple[
        tuple[Any, Any], ...
    ] = ()  # bones whose nearer skin the shape leaves to them, so digits fused into one mitten share it
    seat: tuple[Any, Any] | None = (
        None  # head and tail of the bone a framed accessory sits on
    )


def mesh_weights(
    mesh_object: bpy.types.Object, bone_names: set[str]
) -> tuple[dict[str, int], np.ndarray]:
    """Return the column of each bone the mesh is weighted to and its vertices' weights in those columns."""
    columns: dict[str, int] = {}
    group_columns = {
        group.index: columns.setdefault(group.name, len(columns))
        for group in mesh_object.vertex_groups
        if group.name in bone_names
    }
    weights = np.zeros((len(mesh_object.data.vertices), max(len(columns), 1)))
    for vertex in mesh_object.data.vertices:
        for element in vertex.groups:
            column = group_columns.get(element.group)
            if column is not None:
                weights[vertex.index, column] = element.weight
    return columns, weights


def sample_skin(skeleton: bpy.types.Object, meshes: list[bpy.types.Object]) -> Skin:
    if not meshes:
        empty = np.zeros(0, dtype=np.int64)
        return Skin(
            np.zeros((0, 3)),
            np.zeros((0, 2), dtype=np.int64),
            empty,
            empty,
            np.zeros((0, 1)),
            {},
        )
    to_armature = skeleton.matrix_world.inverted()
    bone_names = {bone.name for bone in skeleton.data.bones}
    columns: dict[str, int] = {}
    positions, edges, corner_edges, corner_faces, blocks = [], [], [], [], []
    offset = edge_offset = face_offset = 0
    for mesh_object in meshes:
        mesh = mesh_object.data
        loop_edges = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("edge_index", loop_edges)
        loop_totals = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_total", loop_totals)
        corner_edges.append(loop_edges.astype(np.int64) + edge_offset)
        corner_faces.append(
            np.repeat(np.arange(len(mesh.polygons)), loop_totals) + face_offset
        )
        edge_offset += len(mesh.edges)
        face_offset += len(mesh.polygons)
        coordinates = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", coordinates)
        matrix = np.array(to_armature @ mesh_object.matrix_world)
        positions.append(coordinates.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        indices = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", indices)
        edges.append(indices.reshape(-1, 2).astype(np.int64) + offset)
        mesh_columns, block = mesh_weights(mesh_object, bone_names)
        for name in mesh_columns:
            columns.setdefault(name, len(columns))
        blocks.append((offset, mesh_columns, block))
        offset += len(mesh.vertices)
    weights = np.zeros((offset, max(len(columns), 1)))
    for start, mesh_columns, block in blocks:
        for name, column in mesh_columns.items():
            weights[start : start + len(block), columns[name]] = block[:, column]
    return _weld_skin(
        Skin(
            np.concatenate(positions),
            np.concatenate(edges),
            np.concatenate(corner_edges),
            np.concatenate(corner_faces),
            weights,
            columns,
        )
    )


def _weld_skin(skin: Skin) -> Skin:
    """Merge vertices that share a position, which imports split along UV seams, so outlines run across them."""
    keys = np.round(skin.positions / 1e-6).astype(np.int64)
    _, first, vertex_of = np.unique(
        keys, axis=0, return_index=True, return_inverse=True
    )
    edges = np.sort(vertex_of.reshape(-1)[skin.edges], axis=1)
    unique_edges, edge_of = np.unique(edges, axis=0, return_inverse=True)
    return Skin(
        skin.positions[first],
        unique_edges,
        edge_of.reshape(-1)[skin.corner_edges],
        skin.corner_faces,
        skin.weights[first],
        skin.columns,
    )


def weight_share(
    weights: np.ndarray, columns: dict[str, int], owners: frozenset[str]
) -> np.ndarray:
    """Return each vertex's share of its weight held by the owner bones, from 0 to 1."""
    held_columns = [columns[name] for name in owners if name in columns]
    total = weights.sum(axis=1)
    held = (
        weights[:, held_columns].sum(axis=1) if held_columns else np.zeros(len(total))
    )
    return np.divide(held, total, out=np.zeros_like(total), where=total > 0.0)


def skin_ownership(skin: Skin, owners: frozenset[str]) -> np.ndarray:
    """Return each vertex's share of its weight held by the owner bones, from 0 to 1."""
    return weight_share(skin.weights, skin.columns, owners)


def _slice_loops(crossing: np.ndarray, skin: Skin) -> np.ndarray:
    """Label each crossing edge with the outline it belongs to, edges joined through the faces they share."""
    order = np.full(len(skin.edges), -1)
    order[crossing] = np.arange(len(crossing))
    parent = np.arange(len(crossing))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    corners = order[skin.corner_edges] >= 0
    faces = skin.corner_faces[corners]
    members = order[skin.corner_edges[corners]]
    sorting = np.argsort(faces, kind="stable")
    faces, members = faces[sorting], members[sorting]
    for i in np.nonzero(faces[1:] == faces[:-1])[0]:
        parent[root(members[i])] = root(members[i + 1])
    return np.array([root(i) for i in range(len(crossing))], dtype=np.int64)


def slice_skin(
    skin: Skin, ownership: np.ndarray, origin: np.ndarray, normal: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the outline a plane cuts around its origin where the owners hold most of the skin, then the whole outline."""
    distance = (skin.positions - origin) @ normal
    start, end = skin.edges[:, 0], skin.edges[:, 1]
    crossing = np.nonzero((distance[start] >= 0.0) != (distance[end] >= 0.0))[0]
    if len(crossing) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    start, end = start[crossing], end[crossing]
    blend = distance[start] / (distance[start] - distance[end])
    held = (
        ownership[start] + (ownership[end] - ownership[start]) * blend
        > CONTROL_FIT_OWNERSHIP
    )
    points = (
        skin.positions[start]
        + (skin.positions[end] - skin.positions[start]) * blend[:, None]
    )
    loops = _slice_loops(crossing, skin)
    owned_loops = np.unique(loops[held])
    if len(owned_loops) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    offsets = points - origin
    reach = np.linalg.norm(offsets, axis=1)
    across = np.cross(normal, offsets[np.argmax(reach)])
    across /= max(np.linalg.norm(across), 1e-9)
    angles = np.arctan2(offsets @ across, offsets @ np.cross(across, normal))

    def surrounds(loop: int) -> bool:
        turns = np.sort(angles[loops == loop])
        gaps = np.diff(np.concatenate((turns, turns[:1] + 2.0 * math.pi)))
        return float(gaps.max()) < math.radians(120.0)

    around = [loop for loop in owned_loops if surrounds(loop)]
    if around:
        chosen = max(around, key=lambda loop: float(np.median(reach[loops == loop])))
    else:
        chosen = min(owned_loops, key=lambda loop: float(reach[loops == loop].min()))
    return points[(loops == chosen) & held], points[loops == chosen]


def _turned(angle: float) -> np.ndarray:
    """Return the rows of a 2D frame turned by the angle in radians."""
    return np.array(
        [[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]]
    )


def fit_box(
    points: np.ndarray, turn: bool = True
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return the center, angle in radians and half sizes of the tightest box around 2D points."""
    best = None
    for angle in np.radians(np.arange(0.0, 180.0, 3.0)) if turn else (0.0,):
        axes = _turned(float(angle))
        projected = points @ axes.T
        low, high = projected.min(axis=0), projected.max(axis=0)
        area = float(np.prod(high - low))
        if best is None or area < best[0]:
            best = (area, float(angle), axes, low, high)
    _, angle, axes, low, high = best
    return (low + high) / 2.0 @ axes, angle, np.maximum((high - low) / 2.0, 1e-6)


def fit_ellipse(
    points: np.ndarray, turn: bool = True
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return the center, angle in radians and radii of an ellipse around 2D points, along their tightest box."""
    center, angle, half = fit_box(points, turn)
    projected = (points - center) @ _turned(angle).T
    reach = np.percentile(np.linalg.norm(projected / half, axis=1), 97)
    return center, angle, half * reach


def segment_distance(
    points: np.ndarray, head: Sequence[float], tail: Sequence[float]
) -> np.ndarray:
    """Return each point's distance to the segment from head to tail."""
    head, along = np.asarray(head, float), np.subtract(tail, head)
    share = np.clip((points - head) @ along / max(float(along @ along), 1e-12), 0, 1)
    return np.linalg.norm(points - (head + share[:, None] * along), axis=1)


def _owned_by(
    skeleton: bpy.types.Object,
    bone_name: str,
    claimed: set[str],
    interpolation: dict[str, SystemDict],
) -> set[str]:
    """Return the bone and the bones no system claims whose skin goes with it."""
    parents = {
        bone.name: bone.parent.name if bone.parent else None
        for bone in skeleton.data.bones
    }
    return owned_bones(bone_name, parents, claimed, interpolation)


def _on_midline(vector: mathutils.Vector) -> mathutils.Vector:
    return mathutils.Vector((0.0, vector.y, vector.z))


def _control_fits(
    skeleton: bpy.types.Object, systems: list[SystemDict], skin: Skin
) -> dict[str, ControlFit]:
    """Return where each control's shape should sit on the skin, by its role."""
    systems = buildable(systems)
    bones = skeleton.data.bones
    claimed = extract_bone_names(systems)
    interpolation = interpolation_bones(systems)

    def owned(*names: str | None) -> frozenset[str]:
        return frozenset().union(
            *(
                _owned_by(skeleton, name, claimed, interpolation)
                for name in names
                if name
            )
        )

    def ring(
        control: str,
        fractions: tuple[float, ...],
        *names: str | None,
        **options: Any,
    ) -> None:
        control_bone = bones.get(control)
        if control_bone is None:
            return
        frame = control_bone.matrix_local.to_3x3()
        origins = tuple(
            control_bone.head_local.lerp(control_bone.tail_local, fraction)
            for fraction in fractions
        )
        fits[control] = ControlFit(
            origins, frame.col[1], frame.col[0], owned(*names), **options
        )

    fits: dict[str, ControlFit] = {}
    arms = [system for system in systems if system["type"] == "arm"]
    legs = [system for system in systems if system["type"] == "leg"]
    hands = {arm["hand"] for arm in arms}
    held: dict[str | None, list[str]] = {}
    for system in systems:
        if system["type"] == "finger" and system.get("chain"):
            hand = bones.get(system["chain"][0])
            while hand is not None and hand.name not in hands:
                hand = hand.parent
            held.setdefault(hand and hand.name, []).extend(
                name
                for name in (
                    *system["chain"],
                    *(entry["bone"] for entry in system.get("interpolation") or []),
                )
                if name in bones
            )
    digits = {name: names for names in held.values() for name in names}
    for system in systems:
        system_type = system["type"]
        if system_type == "arm":
            side = system["side"]
            ring(f"Arm_Upper_Control_{side}", (0.5, 0.6, 0.7, 0.8), system["upper_arm"])
            ring(f"Arm_Lower_Control_{side}", (0.5,), system["forearm"])
            ring(f"Arm_Hand_Control_{side}", (0.25,), system["hand"])
            shoulder = bones.get(f"Arm_Shoulder_Control_{side}")
            if shoulder is not None and system.get("shoulder"):
                along = shoulder.tail_local - shoulder.head_local
                across = mathutils.Vector((along.x, along.y, 0.0))
                if across.length > 1e-6:
                    fits[shoulder.name] = ControlFit(
                        (shoulder.head_local, shoulder.tail_local),
                        mathutils.Vector((0.0, 0.0, 1.0)),
                        across.normalized(),
                        frozenset(),
                        ControlShape.ARC,
                        span=across.length,
                    )
        elif system_type == "leg":
            side = system["side"]
            foot = bones.get(f"Leg_Foot_Control_{side}")
            if foot is not None:
                frame = foot.matrix_local.to_3x3()
                fits[foot.name] = ControlFit(
                    (foot.head_local,),
                    frame.col[1],
                    frame.col[0],
                    owned(system["lower_leg"], system["foot"], system.get("toe")),
                    ControlShape.HEADPHONE,
                    span=foot.length,
                )
                toe = bones.get(f"Leg_Ball_Control_{side}")
                if toe is not None:
                    frame = toe.matrix_local.to_3x3()
                    ahead = -foot.matrix_local.to_3x3().col[1]
                    ahead.z = 0.0
                    fits[toe.name] = ControlFit(
                        (toe.head_local,),
                        ahead.normalized(),
                        frame.col[0],
                        owned(system["foot"], system.get("toe")),
                        ControlShape.HEADPHONE,
                        span=foot.length,
                    )
                roll = bones.get(f"Leg_Roll_Control_{side}")
                if roll is not None:
                    frame = roll.matrix_local.to_3x3()
                    fits[roll.name] = ControlFit(
                        (roll.head_local,),
                        frame.col[1],
                        frame.col[0],
                        owned(system["foot"], system.get("toe")),
                        ControlShape.LOLLIPOP,
                        span=foot.length,
                    )
        elif system_type == "head":
            head = bones.get("Head_Control")
            if head is not None:
                frame = head.matrix_local.to_3x3()
                fits[head.name] = ControlFit(
                    (head.head_local,),
                    frame.col[1],
                    frame.col[0],
                    owned(system["head"]),
                    ControlShape.HEADPHONE,
                    lift=HEADPHONE_FIT_HEIGHT,
                )
        elif system_type == "finger":
            for i, bone_name in enumerate(system.get("chain") or []):
                rivals = tuple(
                    (bones[name].head_local, bones[name].tail_local)
                    for name in digits.get(bone_name, ())
                    if name != bone_name
                )
                ring(_finger_control_name(system, i), (0.5,), bone_name, rivals=rivals)
        elif system_type == "chain":
            chain = system.get("chain") or []
            seat = bones.get(system.get("parent") or "")
            for bone_name in chain:
                if len(chain) == 1 and seat is not None:
                    ring(
                        chain_control_name(bone_name),
                        (0.5,),
                        bone_name,
                        shape=ControlShape.FRAME,
                        seat=(seat.head_local, seat.tail_local),
                    )
                else:
                    ring(
                        chain_control_name(bone_name),
                        (0.5,),
                        bone_name,
                        shape=ControlShape.SWIVEL,
                    )
        elif system_type == "spine":
            vertebrae = system.get("vertebrae") or []
            chest = bones.get("Spine_Chest_Control")
            upper_arms = [bones.get(arm["upper_arm"]) for arm in arms]
            upper_arms = [bone for bone in upper_arms if bone is not None]
            if chest is not None and upper_arms:
                armpit = sum(
                    bone.head_local.z - 0.35 * bone.length for bone in upper_arms
                ) / len(upper_arms)
                frame = chest.matrix_local.to_3x3()
                axis = frame.col[1]
                distance = (
                    (armpit - chest.head_local.z) / axis.z if abs(axis.z) > 0.1 else 0.0
                )
                fits[chest.name] = ControlFit(
                    (chest.head_local + axis * distance,),
                    axis,
                    frame.col[0],
                    owned(*vertebrae, *(arm.get("shoulder") for arm in arms)),
                    ControlShape.PLATES,
                    turn=False,
                    symmetric=True,
                )
            pelvis = bones.get(system.get("pelvis") or "")
            if pelvis is not None:
                origins = (_on_midline(pelvis.head_local),)
                first = bones.get(vertebrae[0]) if vertebrae else None
                if first is not None:
                    origins += (
                        _on_midline(pelvis.head_local.lerp(first.head_local, 0.5)),
                    )
                owners = owned(
                    system["pelvis"],
                    vertebrae[0] if vertebrae else None,
                    *(leg.get("upper_leg") for leg in legs),
                )
                for control, factor in (
                    ("Spine_Pelvis_Control", 1.25),
                    ("Spine_Hips_Control", 1.1),
                ):
                    control_bone = bones.get(control)
                    if control_bone is None:
                        continue
                    frame = control_bone.matrix_local.to_3x3()
                    fits[control] = ControlFit(
                        origins,
                        frame.col[1],
                        frame.col[0],
                        owners,
                        turn=False,
                        factor=factor,
                        flatten=0.8,
                        symmetric=True,
                    )
    return fits


def _shape_half_extents(shape: bpy.types.Object) -> tuple[float, float]:
    """Return the shape's half extents along its X and Z axes, across the bone."""
    if shape.type != "MESH" or not shape.data.vertices:
        return 1.0, 1.0
    coordinates = np.array([vertex.co for vertex in shape.data.vertices])
    half = (coordinates.max(axis=0) - coordinates.min(axis=0)) / 2.0
    return max(float(half[0]), 1e-3), max(float(half[2]), 1e-3)


def _slice_apart(
    skin: Skin,
    ownership: np.ndarray,
    origins: tuple[mathutils.Vector, ...],
    normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the first origin whose outline stands apart from the rest of the body, else the first with enough skin."""
    fallback = None
    for candidate in origins:
        origin = np.array(candidate)
        points, outline = slice_skin(skin, ownership, origin, normal)
        if len(points) < CONTROL_FIT_MINIMUM_POINTS:
            continue
        reach = np.median(np.linalg.norm(points - origin, axis=1))
        if np.linalg.norm(outline - origin, axis=1).max() < 2.5 * reach:
            return origin, points
        if fallback is None:
            fallback = origin, points
    return fallback


class Outline(NamedTuple):
    """An ellipse around the skin across a bone: its center, its two axes across the bone, its radii and the bone's axis."""

    center: np.ndarray
    first: np.ndarray
    second: np.ndarray
    radii: np.ndarray
    normal: np.ndarray


def fit_outline(skin: Skin, fit: ControlFit, gap: float) -> Outline | None:
    """Return the ellipse a control's shape should follow around the skin its owners hold, or None when too little is found."""
    if fit.rivals:
        return fit_cell(skin, fit)
    ownership = skin_ownership(skin, fit.owners)
    normal = np.array(fit.normal, dtype=float)
    normal /= max(np.linalg.norm(normal), 1e-9)
    across = np.array(fit.across, dtype=float)
    across -= np.dot(across, normal) * normal
    across /= max(np.linalg.norm(across), 1e-9)
    down = np.cross(normal, across)
    found = _slice_apart(skin, ownership, fit.origins, normal)
    if found is None:
        return None
    origin, points = found
    if fit.symmetric:
        points = np.concatenate((points, mirrored(points)))
    flat = np.stack(((points - origin) @ across, (points - origin) @ down), axis=1)
    middle, angle, radii = fit_ellipse(flat, fit.turn)
    return Outline(
        origin + across * middle[0] + down * middle[1],
        across * math.cos(angle) + down * math.sin(angle),
        -across * math.sin(angle) + down * math.cos(angle),
        (radii * CONTROL_FIT_STANDOFF + gap) * fit.factor,
        normal,
    )


def fit_cell(skin: Skin, fit: ControlFit) -> Outline | None:
    """Return the ellipse across the share of the cross-section nearer the control's bone than any rival's, or None when too little is found."""
    origin = np.array(fit.origins[0], dtype=float)
    normal = np.array(fit.normal, dtype=float)
    normal /= max(np.linalg.norm(normal), 1e-9)
    _, outline = slice_skin(skin, np.ones(len(skin.positions)), origin, normal)
    if len(outline) == 0:
        return None
    rival = np.min([segment_distance(outline, *bone) for bone in fit.rivals], axis=0)
    cell = outline[np.linalg.norm(outline - origin, axis=1) <= rival]
    if len(cell) < CONTROL_FIT_MINIMUM_POINTS:
        return None
    across = np.array(fit.across, dtype=float)
    across -= np.dot(across, normal) * normal
    across /= max(np.linalg.norm(across), 1e-9)
    down = np.cross(normal, across)
    flat = np.stack(((cell - origin) @ across, (cell - origin) @ down), axis=1)
    middle, angle, half = fit_box(flat, fit.turn)
    # the cell's sides are where a neighbour's begins, so the shape spans it rather than enclosing it with a gap
    return Outline(
        origin + across * middle[0] + down * middle[1],
        across * math.cos(angle) + down * math.sin(angle),
        -across * math.sin(angle) + down * math.cos(angle),
        half * CONTROL_FIT_STANDOFF * fit.factor,
        normal,
    )


def mirrored(points: np.ndarray) -> np.ndarray:
    """Return points mirrored across X = 0, the character's midline."""
    return points * np.array((-1.0, 1.0, 1.0))


def fit_control_to_skin(
    pose_bone: bpy.types.PoseBone, skin: Skin, fit: ControlFit, gap: float
) -> bool:
    """Place, turn and scale a control's shape around the skin its owners hold, or return False when too little is found."""
    outline = fit_outline(skin, fit, gap)
    if outline is None:
        return False
    center, first, second, radii, normal = outline
    rotation = mathutils.Matrix((first, normal, second)).transposed()
    if rotation.determinant() < 0.0:
        rotation = mathutils.Matrix((first, normal, -second)).transposed()
    rest = pose_bone.bone.matrix_local
    local_rotation = rest.to_3x3().inverted() @ rotation
    half_x, half_z = _shape_half_extents(pose_bone.custom_shape)
    current = pose_bone.custom_shape_scale_xyz
    pose_bone.custom_shape_translation = rest.inverted() @ mathutils.Vector(center)
    pose_bone.custom_shape_rotation_euler = local_rotation.to_euler("XYZ")
    pose_bone.custom_shape_scale_xyz = (
        math.copysign(radii[0] / half_x, current[0]),
        math.copysign(
            fit.flatten * (radii[0] + radii[1]) / (half_x + half_z), current[1]
        ),
        math.copysign(radii[1] / half_z, current[2]),
    )
    return True


PLATES_FIT_HEIGHT = (
    0.5  # half a chest plate's height, as a fraction of the chest's half width
)
PLATES_FIT_DROP = (
    0.5  # how far the plates sit below the armpits, as a fraction of their half height
)


def clear_plates(
    sides: np.ndarray, depths: np.ndarray, around: float, gap: float
) -> tuple[float, float]:
    """Return the middle and half depth of two plates bent around an ellipse this wide that clear every point by the gap, front and back."""
    bend = np.sqrt(np.clip(1.0 - (sides / around) ** 2, 1e-3, 1.0))
    best = None
    for middle in np.linspace(depths.min(), depths.max(), 64):
        half = max(
            float(((depths + gap - middle) / bend).max()),
            float(((middle - depths + gap) / bend).max()),
        )
        if best is None or half < best[1]:
            best = (float(middle), half)
    return best


def fit_plates_to_skin(
    pose_bone: bpy.types.PoseBone, skin: Skin, fit: ControlFit, gap: float
) -> bool:
    """Wrap a control's plates around the body just off the front and back of the skin around its bone, or return False when too little is found."""
    outline = fit_outline(skin, fit, gap)
    if outline is None:
        return False
    center, first, second, radii, normal = outline
    around = float(radii[0])
    height = PLATES_FIT_HEIGHT * around
    center = center - normal * PLATES_FIT_DROP * height
    owned = skin.positions[skin_ownership(skin, fit.owners) > CONTROL_FIT_OWNERSHIP]
    if fit.symmetric:
        owned = np.concatenate((owned, mirrored(owned)))
    offsets = owned - center
    behind = (np.abs(offsets @ first) < around * math.sin(CHEST_SHAPE_SWEEP)) & (
        np.abs(offsets @ normal) < height
    )
    if behind.sum() < CONTROL_FIT_MINIMUM_POINTS:
        return False
    middle, half = clear_plates(
        offsets[behind] @ first, offsets[behind] @ second, around, gap
    )
    center = center + second * middle
    rotation = mathutils.Matrix((first, second, normal)).transposed()
    if rotation.determinant() < 0.0:
        rotation = mathutils.Matrix((-first, second, normal)).transposed()
    rest = pose_bone.bone.matrix_local
    pose_bone.custom_shape_translation = rest.inverted() @ mathutils.Vector(center)
    pose_bone.custom_shape_rotation_euler = (
        rest.to_3x3().inverted() @ rotation
    ).to_euler("XYZ")
    pose_bone.custom_shape_scale_xyz = (around, half, height)
    return True


ARC_FIT_BINS = 14
ARC_FIT_SLICE = 0.15  # half the thickness of the slab a shoulder arc measures, as a fraction of the clavicle's span
ARC_FIT_WIDTH = 0.5  # half a shoulder arc's width, as a fraction of its mean radius


def arc_reach(
    points: np.ndarray, sweep: tuple[float, float] = ARC_SHAPE_SWEEP
) -> np.ndarray:
    """Return how far 2D points reach from the origin in each direction an arc sweeps, NaN where none lie."""
    low, high = sweep
    angles = np.arctan2(points[:, 1], points[:, 0])
    bins = np.floor((angles - low) / (high - low) * ARC_FIT_BINS).astype(int)
    lengths = np.linalg.norm(points, axis=1)
    reach = np.full(ARC_FIT_BINS, np.nan)
    for index in range(ARC_FIT_BINS):
        members = bins == index
        if members.any():
            reach[index] = lengths[members].max()
    return reach


def fit_arc(
    reach: np.ndarray, sweep: tuple[float, float] = ARC_SHAPE_SWEEP
) -> tuple[float, float] | None:
    """Return the radii along X and Y of the smallest ellipse around the origin clearing the reach in each direction an arc sweeps, or None when too few directions hold any."""
    found = ~np.isnan(reach)
    if found.sum() < ARC_FIT_BINS // 2:
        return None
    low, high = sweep
    turns = low + (np.arange(ARC_FIT_BINS)[found] + 0.5) * (high - low) / ARC_FIT_BINS
    points = np.column_stack((np.cos(turns), np.sin(turns))) * reach[found, None]
    best = None
    for aspect in np.linspace(0.3, 1.5, 25):
        radius = float(np.percentile(np.hypot(points[:, 0], points[:, 1] / aspect), 90))
        if best is None or radius * radius * aspect < best[0]:
            best = (radius * radius * aspect, radius, radius * aspect)
    return best[1], best[2]


def _arc_frame(fit: ControlFit) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the front, side and up axes a shoulder arc wraps around, front toward -Y as Blender characters face."""
    up = np.array(fit.normal.normalized())
    front = np.cross(np.array(fit.across.normalized()), up)
    if front[1] > 0.0:
        front = -front
    return front, np.cross(up, front), up


def shoulder_reach(skin: Skin, fit: ControlFit) -> np.ndarray:
    """Return how far the skin reaches from a shoulder arc's joint, front over to back, in a slab across the shoulder."""
    front, side, up = _arc_frame(fit)
    offsets = skin.positions - np.array(fit.origins[-1])
    flat = np.column_stack((offsets @ front, offsets @ up))
    near = (np.abs(offsets @ side) < ARC_FIT_SLICE * fit.span) & (
        np.linalg.norm(flat, axis=1) < fit.span
    )
    return arc_reach(flat[near])


def fit_arc_to_skin(
    pose_bone: bpy.types.PoseBone, fit: ControlFit, reach: np.ndarray, gap: float
) -> bool:
    """Wrap a control's arc front to back over the joint at its tail, clearing the reach, or return False when too little is known."""
    radii = fit_arc(reach)
    if radii is None:
        return False
    across, upward = (radius + gap for radius in radii)
    front, side, up = _arc_frame(fit)
    rotation = mathutils.Matrix((front, side, up)).transposed()
    rest = pose_bone.bone.matrix_local
    pose_bone.custom_shape_translation = rest.inverted() @ mathutils.Vector(
        fit.origins[-1]
    )
    pose_bone.custom_shape_rotation_euler = (
        rest.to_3x3().inverted() @ rotation
    ).to_euler("XYZ")
    pose_bone.custom_shape_scale_xyz = (
        across,
        ARC_FIT_WIDTH * (across + upward) / 2.0,
        upward,
    )
    return True


HEADPHONE_FIT_HEIGHT = 0.3  # fraction of the way up the head the ears sit
HEADPHONE_FIT_SLICE = 0.15  # half the thickness of the slab a headphone measures, as a fraction of its span


def fit_headphone_to_skin(
    pose_bone: bpy.types.PoseBone, skin: Skin, fit: ControlFit, gap: float
) -> bool:
    """Wrap a control's headphone from side to side around the skin, its arc toward the fit's normal, or return False when too little is found."""
    bulge = np.array(fit.normal.normalized())
    side = np.array(fit.across) - np.dot(fit.across, bulge) * bulge
    side /= max(np.linalg.norm(side), 1e-9)
    depth = np.cross(bulge, side)
    center = np.array(fit.origins[0])
    offsets = skin.positions - center
    if fit.owners:
        offsets = offsets[skin_ownership(skin, fit.owners) > CONTROL_FIT_OWNERSHIP]
    span = fit.span
    if fit.lift and len(offsets):
        span = float((offsets @ bulge).max())
        center = center + bulge * fit.lift * span
        offsets = offsets - bulge * fit.lift * span
    if span <= 0.0:
        return False
    flat = np.column_stack((offsets @ side, offsets @ bulge))
    near = (np.abs(offsets @ depth) < HEADPHONE_FIT_SLICE * span) & (
        np.linalg.norm(flat, axis=1) < span
    )
    reach = arc_reach(flat[near], HEADPHONE_SHAPE_SWEEP)
    if fit.mirror:
        reach = np.fmin(reach, reach[::-1])
    radii = fit_arc(reach, HEADPHONE_SHAPE_SWEEP)
    if radii is None:
        return False
    across, outward = (radius + gap for radius in radii)
    rotation = mathutils.Matrix((side, depth, bulge)).transposed()
    rest = pose_bone.bone.matrix_local
    pose_bone.custom_shape_translation = rest.inverted() @ mathutils.Vector(center)
    pose_bone.custom_shape_rotation_euler = (
        rest.to_3x3().inverted() @ rotation
    ).to_euler("XYZ")
    pose_bone.custom_shape_scale_xyz = (across, outward, outward)
    return True


LOLLIPOP_FIT_REACH = (
    0.3  # how far from its stick a lollipop looks for skin, as a fraction of its span
)


def fit_lollipop_to_skin(
    pose_bone: bpy.types.PoseBone, skin: Skin, fit: ControlFit, gap: float
) -> bool:
    """Stretch a control's lollipop along its bone until the circle clears the skin over its pivot, or return False when none is found."""
    axis = np.array(fit.normal.normalized())
    offsets = skin.positions[
        skin_ownership(skin, fit.owners) > CONTROL_FIT_OWNERSHIP
    ] - np.array(fit.origins[0])
    along = offsets @ axis
    away = np.linalg.norm(offsets - np.outer(along, axis), axis=1)
    near = away < LOLLIPOP_FIT_REACH * fit.span
    if not near.any():
        return False
    length = max(float(along[near].max()), 0.0) + gap
    pose_bone.custom_shape_translation = (0.0, 0.0, 0.0)
    pose_bone.custom_shape_rotation_euler = (0.0, 0.0, 0.0)
    pose_bone.custom_shape_scale_xyz = (length, length, length)
    return True


def fit_swivel(
    skin: Skin, fit: ControlFit, gap: float
) -> tuple[np.ndarray, float] | None:
    """Return the center of the skin a control's owners carry and the radius half of it lies within, or None when too little is found."""
    carried = skin.positions[skin_ownership(skin, fit.owners) > CONTROL_FIT_OWNERSHIP]
    if len(carried) < CONTROL_FIT_MINIMUM_POINTS:
        return None
    center = (carried.min(axis=0) + carried.max(axis=0)) / 2.0
    reach = float(np.median(np.linalg.norm(carried - center, axis=1)))
    return center, (reach * CONTROL_FIT_STANDOFF + gap) * fit.factor


def fit_swivel_to_skin(
    pose_bone: bpy.types.PoseBone, skin: Skin, fit: ControlFit, gap: float
) -> bool:
    """Center a control's swivel on the skin it carries and scale it evenly around it, or return False when too little is found."""
    found = fit_swivel(skin, fit, gap)
    if found is None:
        return False
    center, radius = found
    half_x, _ = _shape_half_extents(pose_bone.custom_shape)
    current = pose_bone.custom_shape_scale_xyz
    pose_bone.custom_shape_translation = pose_bone.bone.matrix_local.inverted() @ (
        mathutils.Vector(center)
    )
    pose_bone.custom_shape_rotation_euler = (0.0, 0.0, 0.0)
    pose_bone.custom_shape_scale_xyz = tuple(
        math.copysign(radius / half_x, axis) for axis in current
    )
    return True


FRAME_FACING_SHARE = 0.25  # how far off the bone it sits on, against its own size, an accessory must lie to be framed facing away rather than from the front
FRONT: tuple[float, float, float] = (0.0, -1.0, 0.0)  # characters face -Y


class Frame(NamedTuple):
    """A rectangle around an accessory in armature space: its center, its axes across, out of and up the rectangle, and its half sizes."""

    center: np.ndarray
    axes: np.ndarray
    half_sizes: tuple[float, float]


def fit_frame(
    skin: Skin, fit: ControlFit, bone_axes: np.ndarray, gap: float
) -> Frame | None:
    """Return the rectangle framing the skin a control carries as the orthographic view nearest the way it faces sees it, away from the bone it sits on or from the front when it wraps that bone, in the plane of its bone's axes that best faces that way, or None when too little is found."""
    carried = skin.positions[skin_ownership(skin, fit.owners) > CONTROL_FIT_OWNERSHIP]
    if len(carried) < CONTROL_FIT_MINIMUM_POINTS or fit.seat is None:
        return None
    low, high = carried.min(axis=0), carried.max(axis=0)
    center = (low + high) / 2.0
    head, tail = (np.array(point, dtype=float) for point in fit.seat)
    seat = tail - head
    along = np.clip(np.dot(center - head, seat) / max(np.dot(seat, seat), 1e-12), 0, 1)
    outward = center - (head + along * seat)
    facing = (
        outward
        if np.linalg.norm(outward) > FRAME_FACING_SHARE * np.max(high - low)
        else np.array(FRONT)
    )
    alignments = bone_axes.T @ facing
    index = int(np.argmax(np.abs(alignments)))
    normal = bone_axes[:, index] * np.sign(alignments[index])
    across = bone_axes[:, (index + 1) % 3]
    up = np.cross(across, normal)
    axes = np.column_stack((across, normal, up))
    view = np.zeros(3)
    view[int(np.argmax(np.abs(facing)))] = np.sign(facing[np.argmax(np.abs(facing))])
    lift = (carried @ normal).max() + gap
    seen = carried + np.outer((lift - carried @ normal) / np.dot(view, normal), view)
    local = seen @ axes
    low, high = local.min(axis=0), local.max(axis=0)
    middle = (low + high) / 2.0
    middle[1] = lift
    return Frame(
        axes @ middle,
        axes,
        ((high[0] - low[0]) / 2.0 + gap, (high[2] - low[2]) / 2.0 + gap),
    )


def fit_frame_to_skin(
    pose_bone: bpy.types.PoseBone, skin: Skin, fit: ControlFit, gap: float
) -> bool:
    """Lay a control's rectangle around the accessory it carries, on the side it faces, or return False when too little is found."""
    rest = pose_bone.bone.matrix_local
    found = fit_frame(skin, fit, np.array(rest.to_3x3()), gap)
    if found is None:
        return False
    half_x, half_z = _shape_half_extents(pose_bone.custom_shape)
    pose_bone.custom_shape_translation = rest.inverted() @ mathutils.Vector(
        found.center
    )
    pose_bone.custom_shape_rotation_euler = (
        rest.to_3x3().inverted() @ mathutils.Matrix(found.axes.tolist())
    ).to_euler()
    pose_bone.custom_shape_scale_xyz = (
        found.half_sizes[0] / half_x,
        1.0,
        found.half_sizes[1] / half_z,
    )
    return True


def _build_control_to_deform_map(systems: list[SystemDict]) -> dict[str, str]:
    """Build a mapping from every control bone name to its corresponding deform bone name."""
    systems = buildable(systems)
    mapping = {}
    for system in systems:
        system_type = system["type"]
        if system_type == "spine":
            pelvis = system.get("pelvis")
            if pelvis:
                mapping["Spine_Pelvis_Control"] = pelvis
                mapping["Spine_Hips_Control"] = pelvis
            vertebrae = system.get("vertebrae") or []
            if vertebrae:
                mapping["Spine_Chest_Control"] = vertebrae[-1]
        elif system_type == "arm":
            side = system["side"]
            if system.get("shoulder"):
                mapping[f"Arm_Shoulder_Control_{side}"] = system["shoulder"]
            mapping[f"Arm_Upper_Control_{side}"] = system["upper_arm"]
            mapping[f"Arm_Lower_Control_{side}"] = system["forearm"]
            mapping[f"Arm_Hand_Control_{side}"] = system["hand"]
        elif system_type == "leg":
            side = system["side"]
            mapping[f"Leg_Foot_Control_{side}"] = system["foot"]
            mapping[ankle_name(side)] = system["foot"]
            if system.get("toe"):
                mapping[f"Leg_Roll_Control_{side}"] = system["toe"]
                mapping[f"Leg_Ball_Control_{side}"] = system["toe"]
        elif system_type == "head":
            mapping["Head_Control"] = system["head"]
        elif system_type == "finger":
            for i, bone_name in enumerate(system.get("chain") or []):
                mapping[_finger_control_name(system, i)] = bone_name
        elif system_type == "chain":
            mapping.update(_followed_bones(system))
    return mapping


SHOW_INFLUENCE_PROPERTY_NAME: str = "yello_show_influence"


def influence_shown(skeleton: bpy.types.Object) -> bool:
    """Return whether the armature tints the skin its active control or deforming bone moves."""
    return bool(skeleton.data.get(SHOW_INFLUENCE_PROPERTY_NAME))


def control_influence_bones(systems: list[SystemDict], control_name: str) -> set[str]:
    """Return the deform bones whose skin a control moves directly."""
    for system in systems:
        side = system.get("side")
        if system["type"] == "leg" and control_name.endswith(f"_{side}"):
            if control_name.startswith("Leg_Pole_Control"):
                return {system["upper_leg"], system["lower_leg"]}
            if control_name.startswith(
                ("Leg_Foot_Control", "Leg_Ankle", "Leg_Roll_Control")
            ):
                return {name for name in (system["foot"], system.get("toe")) if name}
        elif system["type"] == "head" and control_name == "Head_Control":
            return {name for name in (system.get("neck"), system["head"]) if name}
        elif system["type"] == "spine" and control_name == "Spine_Chest_Control":
            vertebrae = system.get("vertebrae") or []
            return set(vertebrae[1:] or vertebrae)
    deform = _build_control_to_deform_map(systems).get(control_name)
    return {deform} if deform else set()


def control_influence(
    skeleton: bpy.types.Object, systems: list[SystemDict], control_name: str
) -> frozenset[str]:
    """Return the deform bones whose skin a control moves, with the descendants no system claims."""
    claimed = extract_bone_names(systems)
    interpolation = interpolation_bones(systems)
    return frozenset().union(
        *(
            _owned_by(skeleton, name, claimed, interpolation)
            for name in control_influence_bones(systems, control_name)
        )
    )


def collect_bones(
    armature: bpy.types.Object,
    internals: Sequence[str] = (),
    systems: list[SystemDict] | None = None,
) -> None:
    """Sort the armature's bones into the Deformers, Mappables, Internals and Controls collections, each bone joining every one it belongs to, its systems read from the armature unless given."""
    data = armature.data
    bones = data.edit_bones if armature.mode == "EDIT" else data.bones
    unmapped = unmapped_bones(
        bones, load_systems(armature) if systems is None else systems
    )
    members: dict[str, list] = {name: [] for name in BONE_CATEGORIES}
    for bone in bones:
        internal = bone.name in internals or is_internal(bone)
        control = shown_with_controls(bone.name)
        rig = internal or control
        if bone.use_deform and not rig:
            members[DEFORMERS_COLLECTION].append(bone)
        if not rig and bone.name not in unmapped:
            members[MAPPABLES_COLLECTION].append(bone)
        if internal:
            members[INTERNALS_COLLECTION].append(bone)
        if control:
            members[CONTROLS_COLLECTION].append(bone)
    for name, category_bones in members.items():
        if not category_bones:
            continue
        collection = data.collections_all.get(name) or data.collections.new(name)
        for bone in category_bones:
            collection.assign(bone)
    # The twist, blend and palm bones' own collection, before they joined the Deformers.
    if (legacy := data.collections_all.get("Interpolation")) is not None:
        data.collections.remove(legacy)


def mappable_bones(armature: bpy.types.Object) -> list[bpy.types.Bone]:
    """Return the armature's Mappables, the bones in that collection or, without one, every skeleton bone but the twist, blend, palm and Misc bones."""
    collection = armature.data.collections_all.get(MAPPABLES_COLLECTION)
    if collection is not None:
        return list(collection.bones)
    unmapped = unmapped_bones(armature.data.bones, load_systems(armature))
    return [
        bone
        for bone in armature.data.bones
        if not is_rig_bone(bone) and bone.name not in unmapped
    ]


def drop_weightless_deformers(armature: bpy.types.Object) -> list[str]:
    """Stop flagging as deforming the bones that no mesh skinned to the armature gives any weight, and return their names."""
    meshes = [
        obj
        for obj in bpy.data.objects
        if obj.type == "MESH"
        and any(
            modifier.type == "ARMATURE" and modifier.object == armature
            for modifier in obj.modifiers
        )
    ]
    if not meshes:
        return []
    weighted = set()
    for mesh in meshes:
        indices = {
            group.group
            for vertex in mesh.data.vertices
            for group in vertex.groups
            if group.weight > 0.0
        }
        weighted |= {mesh.vertex_groups[index].name for index in indices}
    dropped = [
        bone.name
        for bone in armature.data.bones
        if bone.use_deform and bone.name not in weighted
    ]
    for name in dropped:
        armature.data.bones[name].use_deform = False
    return dropped


def bone_category(
    armature: bpy.types.Object, category: str
) -> bpy.types.BoneCollection | None:
    """Return the armature's collection for a category, sorting its bones into the categories first when it has none."""
    if category not in armature.data.collections_all:
        collect_bones(armature)
    return armature.data.collections_all.get(category)


def category_shown(armature: bpy.types.Object, category: str) -> bool:
    """Return whether the armature shows its bones of a category."""
    collection = armature.data.collections_all.get(category)
    return collection is not None and collection.is_visible


def show_controls_and_meshes(armature: bpy.types.Object) -> None:
    """Show the controls and the skinned meshes alone, hiding the other categories and clearing every bone's own hide flag so the collections decide."""
    for bone in armature.data.bones:
        bone.hide = False
    for name in BONE_CATEGORIES:
        collection = armature.data.collections_all.get(name)
        if collection is not None:
            collection.is_visible = name == CONTROLS_COLLECTION
    show_meshes(armature, True)


def meshes_shown(armature: bpy.types.Object) -> bool:
    """Return whether any mesh skinned to the armature shows in the viewport."""
    return any(not mesh.hide_get() for mesh in get_skinned_meshes(armature))


def show_meshes(armature: bpy.types.Object, shown: bool) -> None:
    """Show or hide the meshes skinned to the armature, as their eye in the outliner does."""
    for mesh in get_skinned_meshes(armature):
        mesh.hide_set(not shown)


def has_control_rig(armature: bpy.types.Object) -> bool:
    """Return whether the armature carries Yello control bones."""
    return any(CONTROL_SUFFIX in bone.name for bone in armature.data.bones)


def apply_adaptive_control_scales(
    skeleton: bpy.types.Object,
    systems: list[SystemDict],
) -> None:
    """Fit each control's display shape to the skinned mesh around it.

    Rings follow the outline the skin makes across the bone, shoulder arcs wrap
    front to back over the joint they end at, the same on both sides, headphones
    go ear to ear over the head and around the back of each ankle, and any control too little skin is found for
    falls back to the perpendicular radius of its deform bone's vertices, or five
    percent of the character's height. The sign on each axis is preserved so that
    intentional flips (e.g. Spine_Hips_Control) are not overridden.
    """
    _POLE_CONTROL_SCALE = 0.05

    meshes = get_skinned_meshes(skeleton)
    extents = compute_mesh_bounding_extents(meshes)
    fallback_scale = extents[2] * 0.05
    skin = sample_skin(skeleton, meshes)
    fits = _control_fits(skeleton, systems, skin)
    reaches = [
        shoulder_reach(skin, fit)
        for fit in fits.values()
        if fit.shape is ControlShape.ARC
    ]
    shared_reach = np.fmin.reduce(np.array(reaches), axis=0) if reaches else None
    control_to_deform = _build_control_to_deform_map(systems)
    pole_names = {
        f"Leg_Pole_Control_{system['side']}"
        for system in systems
        if system["type"] == "leg"
    }
    for pose_bone in skeleton.pose.bones:
        if not pose_bone.custom_shape or GUIDE_SUFFIX in pose_bone.name:
            continue
        pose_bone.use_custom_shape_bone_size = False
        shape_half_extent = compute_shape_perpendicular_half_extent(
            pose_bone.custom_shape
        )
        if pose_bone.name == ROOT_CONTROL:
            world_scale = max(extents[0], extents[1]) / 2.0 * 1.30 / shape_half_extent
            pose_bone.custom_shape_scale_xyz = (
                world_scale,
                world_scale,
                world_scale,
            )
            continue
        if pose_bone.name in pole_names:
            pole_scale = _POLE_CONTROL_SCALE / shape_half_extent
            pose_bone.custom_shape_scale_xyz = (
                pole_scale,
                pole_scale,
                pole_scale,
            )
            continue
        fit = fits.get(pose_bone.name)
        gap = extents[2] * CONTROL_FIT_GAP
        if fit is None:
            fitted = False
        elif fit.shape is ControlShape.ARC:
            fitted = fit_arc_to_skin(pose_bone, fit, shared_reach, gap)
        elif fit.shape is ControlShape.HEADPHONE:
            fitted = fit_headphone_to_skin(pose_bone, skin, fit, gap)
        elif fit.shape is ControlShape.PLATES:
            fitted = fit_plates_to_skin(pose_bone, skin, fit, gap)
        elif fit.shape is ControlShape.LOLLIPOP:
            fitted = fit_lollipop_to_skin(pose_bone, skin, fit, gap)
        elif fit.shape is ControlShape.SWIVEL:
            fitted = fit_swivel_to_skin(pose_bone, skin, fit, gap)
        elif fit.shape is ControlShape.FRAME:
            fitted = fit_frame_to_skin(pose_bone, skin, fit, gap)
        else:
            fitted = fit_control_to_skin(pose_bone, skin, fit, gap)
        if fitted:
            continue
        deform_bone_name = control_to_deform.get(pose_bone.name)
        radius = (
            compute_bone_perpendicular_radius(skeleton, deform_bone_name, meshes)
            if deform_bone_name
            else None
        )
        radius = radius if radius is not None else fallback_scale
        if fit is not None and fit.shape is ControlShape.RING:
            pose_bone.custom_shape_translation = (
                pose_bone.bone.matrix_local.inverted() @ fit.origins[0]
            )
        scale = radius / shape_half_extent
        if pose_bone.name == "Spine_Hips_Control":
            scale *= 0.9
        current = pose_bone.custom_shape_scale_xyz
        pose_bone.custom_shape_scale_xyz = (
            math.copysign(scale, current[0]),
            math.copysign(scale, current[1]),
            math.copysign(scale, current[2]),
        )


def setup_spine_splineik(
    skeleton: bpy.types.Object,
    systems: list[SystemDict],
    context: bpy.types.Context,
    bone_data: BoneDataDict,
    container: bpy.types.Object | None = None,
) -> bpy.types.Object | None:
    """Create the Spline IK curve for the spine, hooked to CR_Hips and CR_Chest.

    The curve is parented to container (or skeleton if None). The Spline IK
    constraint itself is added on the deform skeleton side in wire_deform_constraints.
    Should be called after setup_control_rig_pose while skeleton is in POSE mode.
    Returns the curve, or None without a spine, with skeleton in POSE mode.
    """
    spine_sys = next((s for s in systems if s["type"] == "spine"), None)
    if spine_sys is None:
        return None

    chain = spine_sys.get("vertebrae") or []
    if not chain or chain[0] not in bone_data or chain[-1] not in bone_data:
        return None

    matrix_world = skeleton.matrix_world
    start_pos = matrix_world @ bone_data[chain[0]]["head"]
    end_pos = matrix_world @ bone_data[chain[-1]]["tail"]

    curve_name = f"{skeleton.name}_Spine_Curve"
    curve_data = bpy.data.curves.new(curve_name, "CURVE")
    curve_data.dimensions = "3D"
    # Fine enough that the curve's path lets fit_spine_curve hold the vertebrae within a hundredth of a millimetre.
    curve_data.resolution_u = 64
    spline = curve_data.splines.new("BEZIER")
    spline.bezier_points.add(1)

    spine_dir = (end_pos - start_pos).normalized()
    spine_len = (end_pos - start_pos).length

    start_point = spline.bezier_points[0]
    start_point.co = start_pos
    start_point.handle_left_type = "FREE"
    start_point.handle_right_type = "FREE"
    start_point.handle_left = start_pos - spine_dir * spine_len / 3
    start_point.handle_right = start_pos + spine_dir * spine_len / 3

    end_point = spline.bezier_points[1]
    end_point.co = end_pos
    end_point.handle_left_type = "FREE"
    end_point.handle_right_type = "FREE"
    end_point.handle_left = end_pos - spine_dir * spine_len / 3
    end_point.handle_right = end_pos + spine_dir * spine_len / 3

    parent = container or skeleton
    curve_obj = bpy.data.objects.new(curve_name, curve_data)
    for col in parent.users_collection:
        col.objects.link(curve_obj)
    curve_obj.parent = parent
    curve_obj.hide_render = True

    hook_hips = curve_obj.modifiers.new("Hook_Hips", "HOOK")
    hook_hips.object = skeleton
    hook_hips.subtarget = "Spine_Hips_Control"
    hook_hips.vertex_indices_set([0, 1, 2])

    point_count = len(curve_obj.data.splines[0].bezier_points)
    last_point_start = (point_count - 1) * 3
    hook_chest = curve_obj.modifiers.new("Hook_Chest", "HOOK")
    hook_chest.object = skeleton
    hook_chest.subtarget = "Spine_Chest_Control"
    hook_chest.vertex_indices_set(
        [last_point_start, last_point_start + 1, last_point_start + 2]
    )

    curve_obj.hide_viewport = True
    context.view_layer.objects.active = skeleton
    bpy.ops.object.mode_set(mode="POSE")
    return curve_obj


def _add_copy_transforms(
    skeleton: bpy.types.Object, deform_bone: str, control_bone: str
) -> None:
    pose_bone = skeleton.pose.bones.get(deform_bone)
    if pose_bone is None:
        return
    if control_bone not in skeleton.pose.bones:
        return
    constraint = pose_bone.constraints.new("COPY_TRANSFORMS")
    constraint.name = CONTROL_RIG_CONSTRAINT_NAME
    constraint.target = skeleton
    constraint.subtarget = control_bone
    constraint.target_space, constraint.owner_space = "WORLD", "WORLD"


def _rest_pole_angle(
    armature: bpy.types.Object, upper_leg_name: str, lower_leg_name: str, pole_name: str
) -> float:
    """Return the IK pole angle that holds a leg chain at its rest pose, whatever its roll."""
    bones = armature.data.bones
    upper_leg = bones[upper_leg_name]
    lower_leg = bones[lower_leg_name]
    upper_leg_axis = upper_leg.tail_local - upper_leg.head_local
    pole_normal = (lower_leg.tail_local - upper_leg.head_local).cross(
        bones[pole_name].head_local - upper_leg.head_local
    )
    pole_axis = pole_normal.cross(upper_leg_axis)
    x_axis = upper_leg.matrix_local.to_3x3().col[0]
    angle = x_axis.angle(pole_axis)
    return -angle if x_axis.cross(pole_axis).dot(upper_leg_axis) > 0 else angle


def _drive(
    armature: bpy.types.Object,
    owner: Any,
    path: str,
    expression: str,
    index: int = -1,
    properties: dict[str, tuple[str, str]] | None = None,
    distances: dict[str, tuple[str, str]] | None = None,
) -> None:
    """Drive a property by an expression of custom properties on bones, distances between bone heads and the armature's scale `s`."""
    owner.driver_remove(path, index)
    driver = owner.driver_add(path, index).driver
    driver.type = "SCRIPTED"
    for name, (bone, prop) in (properties or {}).items():
        variable = driver.variables.new()
        variable.name, variable.type = name, "SINGLE_PROP"
        target = variable.targets[0]
        target.id_type, target.id = "OBJECT", armature
        target.data_path = f'pose.bones["{bone}"]["{prop}"]'
    for name, bones in (distances or {}).items():
        variable = driver.variables.new()
        variable.name, variable.type = name, "LOC_DIFF"
        for target, bone in zip(variable.targets, bones):
            target.id, target.bone_target = armature, bone
            target.transform_space = "WORLD_SPACE"
    if distances:
        variable = driver.variables.new()
        variable.name, variable.type = "s", "TRANSFORMS"
        target = variable.targets[0]
        target.id, target.transform_type = armature, "SCALE_AVG"
        target.transform_space = "WORLD_SPACE"
    driver.expression = expression


def _add_slider(
    pose_bone: bpy.types.PoseBone, name: str, value: float, description: str
) -> None:
    pose_bone[name] = value
    pose_bone.id_properties_ui(name).update(
        min=0.0, max=1.0, default=value, description=description
    )


def _wire_neck(armature: bpy.types.Object, system: SystemDict) -> None:
    """Stretch the neck from the chest to the head control, turning it by half the head's twist and thinning or thickening it by the head control's Squash."""
    pose_bones = armature.pose.bones
    neck = pose_bones.get(system.get("neck") or "")
    control = pose_bones.get("Head_Control")
    if neck is None or control is None or not system.get("head"):
        return
    _add_twist_transform(
        armature,
        neck,
        f"{CONTROL_RIG_CONSTRAINT_NAME} Twist",
        control.name,
        "LOCAL",
        0.5,
        "AFTER",
    )
    _add_slider(
        control,
        SQUASH_PROPERTY,
        0.5,
        "How much the neck thins as the head pulls it and thickens as the head pushes it, 1 keeping its volume",
    )
    constraint = neck.constraints.new("STRETCH_TO")
    constraint.name = f"{CONTROL_RIG_CONSTRAINT_NAME} Neck"
    constraint.target = armature
    constraint.subtarget = control.name
    constraint.rest_length = neck.bone.length
    constraint.volume = "VOLUME_XZX"
    constraint.keep_axis = "SWING_Y"
    _drive(
        armature,
        constraint,
        "bulge",
        "squash",
        properties={"squash": (control.name, SQUASH_PROPERTY)},
    )


def _squash_spine(
    armature: bpy.types.Object, constraint: bpy.types.SplineIKConstraint
) -> None:
    """Thin the spine as the chest pulls it and thicken it as the chest pushes it, by the chest control's Squash."""
    control = armature.pose.bones.get("Spine_Chest_Control")
    if control is None:
        return
    _add_slider(
        control,
        SQUASH_PROPERTY,
        0.5,
        "How much the spine thins as the chest pulls it and thickens as the chest pushes it, 1 keeping its volume",
    )
    constraint.xz_scale_mode = "VOLUME_PRESERVE"
    _drive(
        armature,
        constraint,
        "bulge",
        "squash",
        properties={"squash": (control.name, SQUASH_PROPERTY)},
    )


def _hang_angle(armature: bpy.types.Object, system: SystemDict, hang: str) -> float:
    """Return the turn about the hang bone's X that lines the rest foot up with the line from hip to ankle."""
    bones = armature.data.bones
    ankle = bones[system["foot"]].head_local
    ball = bones[system["toe"]].head_local if system.get("toe") in bones else None
    x_axis = bones[hang].matrix_local.to_3x3().col[0].normalized()

    def flat(vector: mathutils.Vector) -> mathutils.Vector:
        return vector - vector.dot(x_axis) * x_axis

    foot = flat(
        (ball if ball is not None else bones[system["foot"]].tail_local) - ankle
    )
    leg = flat(ankle - bones[system["upper_leg"]].head_local)
    if foot.length < 1e-6 or leg.length < 1e-6:
        return 0.0
    return math.atan2(x_axis.dot(foot.cross(leg)), foot.dot(leg))


def _wire_leg(armature: bpy.types.Object, system: SystemDict) -> None:
    """Bend the deform leg to its foot, stretch it by its Stretch, thin it by its Squash, hang the foot once it lifts and have the knee's pole follow the foot by its Follow."""
    pose_bones = armature.pose.bones
    side = system["side"]
    names = {part: leg_internal_name(part, side) for part in LegInternal}
    control, target, pole = (
        f"Leg_Foot_Control_{side}",
        ankle_name(side),
        f"Leg_Pole_Control_{side}",
    )
    upper, lower = system["upper_leg"], system["lower_leg"]
    if not all(
        name in pose_bones
        for name in (*names.values(), control, target, pole, upper, lower)
    ):
        return
    bones = armature.data.bones
    # Each segment takes the stretch along its own length rather than shearing under the thigh's.
    bones[lower].inherit_scale = "ALIGNED"
    reach = bones[upper].length + bones[lower].length
    foot = bones[system["foot"]].length

    control_pose_bone = pose_bones[control]
    _add_slider(
        control_pose_bone,
        LEG_STRETCH_PROPERTY,
        0.5,
        "How far past its length the leg stretches before the foot lifts, 0.5 doubling it and 1 reaching the foot control wherever it goes",
    )
    _add_slider(
        control_pose_bone,
        SQUASH_PROPERTY,
        0.5,
        "How much a stretched leg thins, 1 keeping its volume",
    )
    _add_slider(
        control_pose_bone,
        LEG_HANG_PROPERTY,
        0.5,
        "How far a lifted foot turns down toward the line of the leg",
    )

    ik = pose_bones[lower].constraints.new("IK")
    ik.name = CONTROL_RIG_CONSTRAINT_NAME
    ik.target, ik.subtarget = armature, target
    ik.pole_target, ik.pole_subtarget = armature, pole
    ik.chain_count = 2
    ik.use_stretch = False
    ik.pole_angle = _rest_pole_angle(armature, upper, lower, pole)

    limit = pose_bones[names[LegInternal.REACH]].constraints.new("LIMIT_DISTANCE")
    limit.name = CONTROL_RIG_CONSTRAINT_NAME
    limit.target, limit.subtarget = armature, names[LegInternal.SOCKET]
    limit.owner_space = limit.target_space = "POSE"
    limit.limit_mode = "LIMITDIST_INSIDE"
    _drive(
        armature,
        limit,
        "distance",
        f"{reach} / max(0.001, 1 - stretch)",
        properties={"stretch": (control, LEG_STRETCH_PROPERTY)},
    )

    stretched = f"max(1, d / s / {reach})"
    for axis in range(3):
        _drive(
            armature,
            pose_bones[upper],
            "scale",
            stretched if axis == 1 else f"pow({stretched}, -squash / 2)",
            axis,
            properties={"squash": (control, SQUASH_PROPERTY)},
            distances={"d": (names[LegInternal.SOCKET], target)},
        )

    hang_pose_bone = pose_bones[names[LegInternal.HANG]]
    hang_pose_bone.rotation_mode = "XYZ"
    _drive(
        armature,
        hang_pose_bone,
        "rotation_euler",
        f"hang * min(1, lag / s / {foot}) * {_hang_angle(armature, system, names[LegInternal.HANG])}",
        0,
        properties={"hang": (control, LEG_HANG_PROPERTY)},
        distances={"lag": (control, names[LegInternal.REACH])},
    )
    _follow_foot(armature, side)


def _follow_foot(armature: bpy.types.Object, side: str) -> None:
    """Hang the knee's pole from the root and the foot control, weighted by the pole control's Follow, so it can turn with the foot."""
    pose_bones = armature.pose.bones
    space = pose_bones.get(pole_space_name(side))
    pole = pose_bones.get(f"Leg_Pole_Control_{side}")
    foot = f"Leg_Foot_Control_{side}"
    if space is None or pole is None or foot not in pose_bones:
        return
    _add_slider(
        pole,
        FOLLOW_PROPERTY,
        0.5,
        "How much the knee's pole moves and turns with the foot control rather than the root, 1 following the foot",
    )
    constraint = space.constraints.new("ARMATURE")
    constraint.name = CONTROL_RIG_CONSTRAINT_NAME
    for bone, expression in ((ROOT_CONTROL, "1 - follow"), (foot, "follow")):
        target = constraint.targets.new()
        target.target, target.subtarget = armature, bone
        _drive(
            armature,
            target,
            "weight",
            expression,
            properties={"follow": (pole.name, FOLLOW_PROPERTY)},
        )


def wire_deform_constraints(
    armature: bpy.types.Object,
    systems: list[SystemDict],
    spine_curve: bpy.types.Object | None = None,
) -> None:
    """Drive the skeleton from the controls, through each control's offset bone when one exists, each palm reaching for its digit's first control and each twist and blend bone following its limb."""
    armature.data.pose_position = "POSE"
    pose_bones = armature.pose.bones
    for control_name, deform_name in _driven_deform_bones(systems).items():
        offset = offset_name(deform_name)
        _add_copy_transforms(
            armature,
            deform_name,
            offset if offset in pose_bones else control_name,
        )
    for system in systems:
        system_type = system["type"]
        if system_type == "spine":
            vertebrae = system.get("vertebrae") or []
            if vertebrae:
                last_pose_bone = pose_bones.get(vertebrae[-1])
                if spine_curve and last_pose_bone:
                    constraint = last_pose_bone.constraints.new("SPLINE_IK")
                    constraint.name = CONTROL_RIG_CONSTRAINT_NAME
                    constraint.target = spine_curve
                    constraint.chain_count = len(vertebrae)
                    constraint.use_chain_offset = False
                    constraint.use_even_divisions = False
                    constraint.use_curve_radius = False
                    constraint.y_scale_mode = "FIT_CURVE"
                    _squash_spine(armature, constraint)
                    fit_spine_curve(armature, spine_curve, vertebrae)
                _add_spine_twist(armature, vertebrae)
        elif system_type == "leg":
            _wire_leg(armature, system)
        elif system_type == "head":
            _wire_neck(armature, system)
    for palm, first_joint, control_name in _palms(systems):
        palm_pose_bone = pose_bones.get(palm)
        offset = offset_name(first_joint)
        target = offset if offset in pose_bones else control_name
        if palm_pose_bone is None or target not in pose_bones:
            continue
        constraint = palm_pose_bone.constraints.new("STRETCH_TO")
        constraint.name = CONTROL_RIG_CONSTRAINT_NAME
        constraint.target = armature
        constraint.subtarget = target
        constraint.rest_length = palm_pose_bone.bone.length
        constraint.volume = "NO_VOLUME"
        constraint.keep_axis = "SWING_Y"
    wire_driven_bones(armature, systems)


def _add_twist_transform(
    armature: bpy.types.Object,
    pose_bone: bpy.types.PoseBone,
    name: str,
    target: str,
    target_space: str,
    share: float,
    mix: str,
) -> None:
    """Turn the bone about its Y by `share` of the target's twist about Y, read apart from its swing."""
    constraint = pose_bone.constraints.new("TRANSFORM")
    constraint.name = name
    constraint.target = armature
    constraint.subtarget = target
    constraint.target_space = target_space
    constraint.owner_space = "LOCAL"
    constraint.map_from = "ROTATION"
    constraint.from_rotation_mode = "SWING_TWIST_Y"
    constraint.from_min_y_rot, constraint.from_max_y_rot = -math.pi, math.pi
    constraint.map_to = "ROTATION"
    constraint.map_to_y_from = "Y"
    constraint.to_min_y_rot = -math.pi * share
    constraint.to_max_y_rot = math.pi * share
    constraint.mix_mode_rot = mix
    constraint.use_motion_extrapolate = True


def hips_twist_sign(hips_y: Sequence[float], chest_y: Sequence[float]) -> float:
    """Return the sign that turns the hips control's twist about its own Y into a twist against the chest's, the hips control often pointing down the spine."""
    return 1.0 if sum(h * c for h, c in zip(hips_y, chest_y)) < 0 else -1.0


def fit_spine_curve(
    armature: bpy.types.Object, curve: bpy.types.Object, vertebrae: list[str]
) -> float:
    """Bend the spine curve's handles until its Spline IK leaves the vertebrae at rest, and return the farthest any joint stays off, in metres."""
    pose_bones = [armature.pose.bones[name] for name in vertebrae]
    start, end = curve.data.splines[0].bezier_points

    def bend(handles: np.ndarray) -> None:
        start.handle_right = mathutils.Vector(handles[:3])
        start.handle_left = 2.0 * start.co - start.handle_right
        end.handle_left = mathutils.Vector(handles[3:])
        end.handle_right = 2.0 * end.co - end.handle_left

    def miss() -> np.ndarray:
        bpy.context.view_layer.update()
        joints = [(bone.head, bone.bone.head_local) for bone in pose_bones[1:]]
        joints.append((pose_bones[-1].tail, pose_bones[-1].bone.tail_local))
        return np.concatenate([np.subtract(posed, rest) for posed, rest in joints])

    handles = np.array([*start.handle_right, *end.handle_left])
    error = miss()
    best = (np.abs(error).max(), handles)
    damping = 1e-6
    for step in range(30):
        nudge = 1e-3 if step < 10 else 1e-4
        jacobian = np.empty((len(error), 6))
        for k in range(6):
            nudged = handles.copy()
            nudged[k] += nudge
            bend(nudged)
            jacobian[:, k] = (miss() - error) / nudge
        trial = handles + np.linalg.solve(
            jacobian.T @ jacobian + damping * np.eye(6), -jacobian.T @ error
        )
        bend(trial)
        trial_error = miss()
        if np.abs(trial_error).max() < np.abs(error).max():
            handles, error, damping = trial, trial_error, max(damping / 3.0, 1e-9)
        else:
            damping *= 10.0
        if np.abs(error).max() < best[0]:
            best = (np.abs(error).max(), handles)
    bend(best[1])
    bpy.context.view_layer.update()
    return float(best[0])


def _add_spine_twist(armature: bpy.types.Object, vertebrae: list[str]) -> None:
    """Spread the chest control's twist past the hips control's evenly over the vertebrae, which Spline IK bends but never twists."""
    pose_bones = armature.pose.bones
    bones = armature.data.bones
    if "Spine_Chest_Control" not in bones or "Spine_Hips_Control" not in bones:
        return
    sign = hips_twist_sign(
        bones["Spine_Hips_Control"].matrix_local.col[1][:3],
        bones["Spine_Chest_Control"].matrix_local.col[1][:3],
    )
    share = 1.0 / len(vertebrae)
    for name in vertebrae:
        pose_bone = pose_bones.get(name)
        if pose_bone is None:
            continue
        for target, target_share in (
            ("Spine_Chest_Control", share),
            ("Spine_Hips_Control", sign * share),
        ):
            _add_twist_transform(
                armature,
                pose_bone,
                f"{CONTROL_RIG_CONSTRAINT_NAME} Twist",
                target,
                "LOCAL",
                target_share,
                "AFTER",
            )
            # Spline IK keeps the twist a vertebra has before it solves, so the twist goes first.
            pose_bone.constraints.move(len(pose_bone.constraints) - 1, 0)


def _add_half_swing(
    armature: bpy.types.Object,
    pose_bone: bpy.types.PoseBone,
    target: str,
    share: float,
) -> None:
    """Swing the bone's Y toward the target's tail by `share` of the way."""
    constraint = pose_bone.constraints.new("DAMPED_TRACK")
    constraint.name = f"{CONTROL_RIG_CONSTRAINT_NAME} Blend"
    constraint.target = armature
    constraint.subtarget = target
    constraint.head_tail = 1.0
    constraint.track_axis = "TRACK_Y"
    constraint.influence = share


def wire_driven_bones(armature: bpy.types.Object, systems: list[SystemDict]) -> None:
    """Drive the twist and blend bones the systems list by their shares of the bones they follow, a hand's or foot's blend swinging and twisting about its limb through its hidden bones."""
    pose_bones = armature.pose.bones
    for name, entry in interpolation_bones(systems).items():
        pose_bone = pose_bones.get(name)
        owner, follows = entry["owner"], entry["follows"]
        if entry["type"] == "palm" or pose_bone is None:
            continue
        if owner not in pose_bones or follows not in pose_bones:
            continue
        if entry["type"] == "twist":
            _add_twist_transform(
                armature,
                pose_bone,
                f"{CONTROL_RIG_CONSTRAINT_NAME} Twist",
                follows,
                "LOCAL" if follows == owner else "LOCAL_OWNER_ORIENT",
                entry["twist"],
                "REPLACE",
            )
        elif not entry["end"]:
            _add_half_swing(armature, pose_bone, owner, entry["swing"])
            _add_twist_transform(
                armature,
                pose_bone,
                f"{CONTROL_RIG_CONSTRAINT_NAME} Blend Twist",
                owner,
                "LOCAL",
                entry["twist"],
                "AFTER",
            )
        else:
            limb = pose_bones[owner].parent
            pivot, aim = blend_internal_names(name)
            if limb is None or pivot not in pose_bones or aim not in pose_bones:
                continue
            _add_twist_transform(
                armature,
                pose_bones[pivot],
                f"{CONTROL_RIG_CONSTRAINT_NAME} Blend Twist",
                owner,
                "LOCAL_OWNER_ORIENT",
                entry["twist"],
                "REPLACE",
            )
            _add_half_swing(armature, pose_bones[pivot], aim, entry["swing"])
            constraint = pose_bone.constraints.new("COPY_ROTATION")
            constraint.name = f"{CONTROL_RIG_CONSTRAINT_NAME} Blend"
            constraint.target = armature
            constraint.subtarget = pivot
            constraint.target_space = "LOCAL_OWNER_ORIENT"
            constraint.owner_space = "LOCAL"


def _is_control_rig_spline_ik(constraint: bpy.types.Constraint) -> bool:
    """Return whether the constraint is the control rig Spline IK or a numbered duplicate."""
    return constraint.type == "SPLINE_IK" and constraint.name.startswith(
        CONTROL_RIG_CONSTRAINT_NAME
    )


def _remove_object(obj: bpy.types.Object) -> None:
    """Delete an object and its data once nothing else uses it."""
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if data is not None and data.users == 0:
        bpy.data.batch_remove([data])


def remove_control_rig_containers(skeleton: bpy.types.Object) -> None:
    """Delete the skeleton's control rig containers and the objects grouped under them."""
    containers = [
        child
        for child in skeleton.children
        if CONTROL_RIG_CONTAINER_PROPERTY_NAME in child
    ]
    for container in containers:
        for obj in [*container.children_recursive, container]:
            _remove_object(obj)


def _reads_bones(driver: bpy.types.Driver, names: set[str]) -> bool:
    """Return whether a driver reads any of the named bones, their transforms or their properties."""
    return any(
        target.bone_target in names
        or (
            target.data_path.startswith("pose.bones[")
            and target.data_path.split('"')[1] in names
        )
        for variable in driver.variables
        for target in variable.targets
    )


def remove_control_rig_bones(skeleton: bpy.types.Object) -> None:
    """Remove every control, guide and internal bone, any constraints targeting them and every constraint the control rig named.

    The spine Spline IK constraint and its curve are removed too.
    Should be called in POSE mode. Internally switches to EDIT mode to delete bones,
    then returns to OBJECT mode.
    """
    control_bone_names = {b.name for b in skeleton.data.bones if is_rig_bone(b)}
    spine_curves = []
    for pose_bone in skeleton.pose.bones:
        for constraint in list(pose_bone.constraints):
            if _is_control_rig_spline_ik(constraint):
                curve_object = constraint.target
                if curve_object is not None and curve_object not in spine_curves:
                    spine_curves.append(curve_object)
                pose_bone.constraints.remove(constraint)
            elif (
                constraint.name.startswith(CONTROL_RIG_CONSTRAINT_NAME)
                or getattr(constraint, "subtarget", None) in control_bone_names
            ):
                pose_bone.constraints.remove(constraint)
    for curve_object in spine_curves:
        _remove_object(curve_object)
    for name in (INTERNALS_COLLECTION, CONTROLS_COLLECTION, "Interpolation"):
        collection = skeleton.data.collections_all.get(name)
        if collection is not None:
            skeleton.data.collections.remove(collection)
    if skeleton.animation_data:
        for fcurve in list(skeleton.animation_data.drivers):
            path = fcurve.data_path
            if path.startswith("pose.bones[") and (
                path.split('"')[1] in control_bone_names
                or f'constraints["{CONTROL_RIG_CONSTRAINT_NAME}' in path
                or _reads_bones(fcurve.driver, control_bone_names)
            ):
                skeleton.animation_data.drivers.remove(fcurve)
    for system in load_systems(skeleton) or []:
        if system.get("type") != "leg":
            continue
        upper = skeleton.pose.bones.get(system.get("upper_leg") or "")
        if upper is not None:
            upper.scale = (1.0, 1.0, 1.0)
        lower = skeleton.data.bones.get(system.get("lower_leg") or "")
        if lower is not None:
            lower.inherit_scale = "FULL"
    if not control_bone_names:
        return
    for bone in skeleton.data.bones:
        if CONTROL_SUFFIX not in bone.name:
            bone.hide = False
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = skeleton.data.edit_bones
    for name in list(control_bone_names):
        if name in edit_bones:
            edit_bones.remove(edit_bones[name])
    bpy.ops.object.mode_set(mode="OBJECT")
