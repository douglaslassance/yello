import json
import logging
import math
import re
import urllib.error
from collections.abc import Callable, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

import bpy
import mathutils
import numpy as np

logger = logging.getLogger(__name__)

from . import dracula, ollama
from .control_shapes import ARC_SHAPE_SWEEP, CHEST_SHAPE_SWEEP, HEADPHONE_SHAPE_SWEEP

_PROMPTS_DIR: Path = Path(__file__).parent / "prompts"

SystemDict = dict[str, Any]
BoneDataDict = dict[str, dict[str, Any]]


def _load_prompt(filename: str) -> str:
    return (_PROMPTS_DIR / filename).read_text(encoding="utf-8")


def _format_hierarchy(
    bone_names: list[str], bone_parents: dict[str, str | None]
) -> str:
    """Render the bone hierarchy as an indented tree, children under their parent.

    Deeper indentation means further from the root, so the classifier can order
    chains by anatomy instead of guessing from the digits in bone names (some
    conventions number the spine from the chest down, not the pelvis up).
    """
    name_set = set(bone_names)
    children: dict[str, list[str]] = {}
    roots: list[str] = []
    for name in bone_names:
        parent = bone_parents.get(name)
        if parent and parent in name_set:
            children.setdefault(parent, []).append(name)
        else:
            roots.append(name)
    lines: list[str] = []

    def walk(node: str, depth: int) -> None:
        lines.append(f"{'  ' * depth}- {node}")
        for child in children.get(node, []):
            walk(child, depth + 1)

    for root in roots:
        walk(root, 0)
    return "\n".join(lines)


def classify_bones(
    bone_names: list[str],
    bone_parents: dict[str, str | None] | None = None,
) -> tuple[list[SystemDict] | None, str, str]:
    """Ask Ollama to classify bone names into rig systems.

    bone_parents maps each bone name to its parent's name (or None). When given,
    the hierarchy is sent to the classifier so it can order chains by anatomy
    rather than by the numbering in the names.

    Returns (systems, message, raw) where systems is a list of system dicts,
    or (None, error_message, raw).
    """
    bone_list = "\n".join(f"  - {n}" for n in sorted(bone_names))
    hierarchy = (
        _format_hierarchy(bone_names, bone_parents)
        if bone_parents
        else "(not provided)"
    )
    system = _load_prompt("classify_bones_system.md")
    user = (
        _load_prompt("classify_bones_user.md")
        .replace("{bone_list}", bone_list)
        .replace("{hierarchy}", hierarchy)
    )
    logger.info("classify_bones user prompt:\n%s", user)
    try:
        raw = ollama.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
        data = json.loads(raw or "{}")
        systems = _parse_systems(data, bone_names)
        if systems:
            summary = []
            for system in systems:
                label = (
                    f"{system['type']}.{system.get('side', system.get('name', '-'))}"
                )
                if system["type"] == "leg":
                    label += f"(toe={'yes' if system.get('toe') else 'NO'})"
                summary.append(label)
            return systems, f"Identified: {summary}", raw
        return None, f"Could not parse systems from Ollama response: {raw[:300]}", raw
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        return None, f"Ollama HTTP {exc.code}: {body[:200]}", ""
    except Exception as exc:  # noqa: BLE001
        return None, f"Ollama error: {exc}", ""


def classify_skeleton(
    skeleton: bpy.types.Object,
) -> tuple[list[SystemDict] | None, str, str]:
    """Classify the skeleton's bones into systems, sending its hierarchy along."""
    bones = skeleton.data.bones
    bone_parents = {
        bone.name: (bone.parent.name if bone.parent else None) for bone in bones
    }
    return classify_bones([bone.name for bone in bones], bone_parents)


def _normalize_system_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Return a system object flattened to carry an explicit "type" field.

    Some Ollama responses nest the fields under the system name as the sole key,
    e.g. {"spine": {"vertebrae": [...]}} instead of {"type": "spine", ...}. Left
    unflattened these carry no "type" and every system would be silently dropped.
    """
    if "type" in entry or len(entry) != 1:
        return entry
    ((only_key, only_value),) = entry.items()
    if isinstance(only_value, dict):
        return {"type": only_key, **only_value}
    return entry


def _parse_systems(
    data: dict[str, Any], bone_names: list[str]
) -> list[SystemDict] | None:
    """Parse the systems array from Ollama JSON into validated dicts with resolved bone names."""
    lookup = {n.strip().lower(): n for n in bone_names}

    def resolve(v):
        if isinstance(v, list):
            return next((r for r in (resolve(item) for item in v) if r), None)
        return lookup.get(v.strip().lower()) if isinstance(v, str) else None

    def resolve_chain(lst):
        if not isinstance(lst, list):
            return []
        return [r for r in (resolve(n) for n in lst if isinstance(n, str)) if r]

    systems = []
    for entry in data.get("systems") or []:
        if not isinstance(entry, dict):
            continue
        entry = _normalize_system_entry(entry)
        system_type = entry.get("type")

        if system_type == "spine":
            vertebrae = resolve_chain(entry.get("vertebrae"))
            pelvis = resolve(entry.get("pelvis"))
            if vertebrae or pelvis:
                systems.append(
                    {
                        "type": "spine",
                        "pelvis": pelvis,
                        "vertebrae": vertebrae,
                    }
                )

        elif system_type == "arm":
            upper_arm = resolve(entry.get("upper_arm"))
            forearm = resolve(entry.get("forearm"))
            hand = resolve(entry.get("hand"))
            if not all([upper_arm, forearm, hand]):
                continue
            systems.append(
                {
                    "type": "arm",
                    "side": str(entry.get("side") or "L"),
                    "parent": entry.get("parent"),
                    "shoulder": resolve(entry.get("shoulder")),
                    "upper_arm": upper_arm,
                    "forearm": forearm,
                    "hand": hand,
                }
            )

        elif system_type == "leg":
            upper_leg = resolve(entry.get("upper_leg"))
            lower_leg = resolve(entry.get("lower_leg"))
            foot = resolve(entry.get("foot"))
            if not all([upper_leg, lower_leg, foot]):
                continue
            systems.append(
                {
                    "type": "leg",
                    "side": str(entry.get("side") or "L"),
                    "parent": entry.get("parent"),
                    "upper_leg": upper_leg,
                    "lower_leg": lower_leg,
                    "foot": foot,
                    "toe": resolve(entry.get("toe")),
                }
            )

        elif system_type == "head":
            head = resolve(entry.get("head"))
            if not head:
                continue
            systems.append(
                {
                    "type": "head",
                    "parent": entry.get("parent"),
                    "neck": resolve(entry.get("neck")),
                    "head": head,
                }
            )

        elif system_type == "finger":
            chain = resolve_chain(entry.get("chain"))
            name = entry.get("name")
            if not chain or not name:
                continue
            systems.append(
                {
                    "type": "finger",
                    "name": str(name).lower(),
                    "side": str(entry.get("side") or "L"),
                    "parent": entry.get("parent"),
                    "chain": chain,
                }
            )

    return systems or None


CONTROL_SUFFIX: str = "_Ctrl"
MECHANISM_SUFFIX: str = "_Mch"
GUIDE_SUFFIX: str = (
    "_Guide"  # unselectable bones that only draw, shown and hidden with the controls
)
ROOT_CONTROL: str = "Root_Ctrl"
FINGER_WORDS: dict[str, str] = {
    "thumb": "Thumb",
    "index": "Finger1",
    "middle": "Finger2",
    "ring": "Finger3",
    "pinky": "Finger4",
}
CONTROL_RIG_CONSTRAINT_NAME: str = "Control Rig"
RETARGET_CONSTRAINT_NAME: str = "Retarget"
SYSTEMS_PROPERTY_NAME: str = "yello_systems"
CONTROL_RIG_CONTAINER_PROPERTY_NAME: str = "yello_control_rig_container"

BUILD_MODE_STRICT: str = "STRICT"
BUILD_MODE_LOOSE: str = "LOOSE"

# Armature space axis each system's controls point their Z axis at. Characters face -Y.
CONTROL_ROLL_REFERENCES: dict[str, tuple[float, float, float]] = {
    "spine": (0.0, -1.0, 0.0),
    "head": (0.0, -1.0, 0.0),
    "arm": (0.0, 0.0, 1.0),
    "finger": (0.0, 0.0, 1.0),
    "leg": (0.0, 0.0, 1.0),
}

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
    edit_bones: bpy.types.ArmatureEditBones, scale: float = 1.0
) -> int:
    """Give each bone its stored length, else put its tail on the child it points at, never a twist, blend or palm bone, since glTF stores no lengths and IK reaches for the tails."""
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
            if not is_driven(child.name)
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
    """Persist the classified rig systems on the armature data as JSON.

    Storing the classification lets animation retargeting reuse the rig's
    structure without re-running the bone classifier on the target.
    """
    skeleton.data[SYSTEMS_PROPERTY_NAME] = json.dumps(systems)


def load_systems(skeleton: bpy.types.Object) -> list[SystemDict] | None:
    """Return the rig systems previously stored on the armature, or None."""
    raw = skeleton.data.get(SYSTEMS_PROPERTY_NAME)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def match_bones(
    source_bone_names: list[str],
    target_bone_names: list[str],
) -> tuple[list[tuple[str, str]] | None, str, str]:
    """Ask Ollama to match source bones to target bones by anatomical role.

    For each armature, if control bones (containing '_Ctrl') are present
    only those are sent to Ollama. Otherwise all bones are sent.

    Returns (pairs, message, raw) where pairs is a list of (source, target)
    tuples, or (None, error_message, raw).
    """
    source_controls = [n for n in source_bone_names if CONTROL_SUFFIX in n]
    effective_source = source_controls if source_controls else source_bone_names

    target_controls = [n for n in target_bone_names if CONTROL_SUFFIX in n]
    effective_target = target_controls if target_controls else target_bone_names

    source_list = "\n".join(f"  - {name}" for name in sorted(effective_source))
    target_list = "\n".join(f"  - {name}" for name in sorted(effective_target))

    system = _load_prompt("match_bones_system.md")
    user = (
        _load_prompt("match_bones_user.md")
        .replace("{source_bone_list}", source_list)
        .replace("{target_bone_list}", target_list)
    )
    logger.info("match_bones user prompt:\n%s", user)
    try:
        raw = ollama.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
        data = json.loads(raw or "{}")
        pairs = _parse_bone_pairs(data, effective_source, effective_target)
        if pairs:
            return pairs, f"Matched {len(pairs)} bone pairs", raw
        return (
            None,
            f"Could not parse bone pairs from Ollama response: {raw[:300]}",
            raw,
        )
    except urllib.error.HTTPError as exception:
        body = exception.read().decode(errors="replace")
        return None, f"Ollama HTTP {exception.code}: {body[:200]}", ""
    except Exception as exception:  # noqa: BLE001
        return None, f"Ollama error: {exception}", ""


def _parse_bone_pairs(
    data: dict[str, Any],
    source_bone_names: list[str],
    target_bone_names: list[str],
) -> list[tuple[str, str]] | None:
    """Parse the pairs array from Ollama JSON, validating against actual bone names."""
    source_lookup = {name.strip().lower(): name for name in source_bone_names}
    target_lookup = {name.strip().lower(): name for name in target_bone_names}

    pairs: list[tuple[str, str]] = []
    for entry in data.get("pairs") or []:
        if not isinstance(entry, dict):
            continue
        source_raw = entry.get("source")
        target_raw = entry.get("target")
        if not isinstance(source_raw, str) or not isinstance(target_raw, str):
            continue
        source_resolved = source_lookup.get(source_raw.strip().lower())
        target_resolved = target_lookup.get(target_raw.strip().lower())
        if source_resolved and target_resolved:
            pairs.append((source_resolved, target_resolved))
        else:
            if not source_resolved:
                logger.warning("Ollama returned unknown source bone: %r", source_raw)
            if not target_resolved:
                logger.warning("Ollama returned unknown target bone: %r", target_raw)

    return pairs or None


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
    system_type: str,
    parent: bpy.types.EditBone | None = None,
    connect: bool = False,
) -> bpy.types.EditBone:
    """Create a control along a deform bone, rolled to its system's reference axis instead of the deform roll."""
    edit_bone = _new_edit_bone(
        edit_bones, name, bone["head"], bone["tail"], 0.0, parent, connect
    )
    edit_bone.align_roll(mathutils.Vector(CONTROL_ROLL_REFERENCES[system_type]))
    return edit_bone


def _square_to_midline(edit_bone: bpy.types.EditBone) -> None:
    """Move a control onto X = 0 and roll its X axis to the character's left, so its shape mirrors onto itself."""
    found = midline_axes(edit_bone.head, edit_bone.tail)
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


def mechanism_name(control_name: str) -> str:
    """Return the name of the hidden bone that carries a control's deform bone frame."""
    return control_name.replace(CONTROL_SUFFIX, MECHANISM_SUFFIX)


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


def _finger_ctrl_name(system: SystemDict, index: int) -> str:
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
    """Build Pelvis, Hips and Chest controls and return (hips, chest, deform_to_ctrl)."""
    deform_to_ctrl = {}
    pelvis_edit_bone = None
    hips_edit_bone = None

    if system.get("pelvis") and system["pelvis"] in bone_data:
        bone = bone_data[system["pelvis"]]
        bone_len = (bone["tail"] - bone["head"]).length

        pelvis_base = mathutils.Vector((0.0, bone["head"].y, bone["head"].z))
        bone_length = max(bone_len, 0.05)
        pelvis_edit_bone = _new_edit_bone(
            edit_bones,
            "Spine_Pelvis_Ctrl",
            pelvis_base,
            pelvis_base + mathutils.Vector((0.0, 0.0, bone_length)),
            0.0,
            root_edit_bone,
            False,
        )
        hips_edit_bone = _new_edit_bone(
            edit_bones,
            "Spine_Hips_Ctrl",
            pelvis_base,
            pelvis_base + mathutils.Vector((0.0, 0.0, -max(bone_len * 0.5, 0.05))),
            0.0,
            pelvis_edit_bone,
            False,
        )
        deform_to_ctrl[system["pelvis"]] = pelvis_edit_bone

    chain = [n for n in (system.get("vertebrae") or []) if n in bone_data]
    chest_edit_bone = hips_edit_bone or pelvis_edit_bone or root_edit_bone

    if chain:
        chest_edit_bone = _new_control_bone(
            edit_bones,
            "Spine_Chest_Ctrl",
            bone_data[chain[-1]],
            "spine",
            pelvis_edit_bone or root_edit_bone,
        )
        _square_to_midline(chest_edit_bone)

    return hips_edit_bone, chest_edit_bone, deform_to_ctrl


def _build_arm_system(
    edit_bones: bpy.types.ArmatureEditBones,
    system: SystemDict,
    bone_data: BoneDataDict,
    parent_edit_bone: bpy.types.EditBone,
    deform_to_ctrl: dict[str, bpy.types.EditBone],
) -> None:
    """Build arm FK control bones and register them in deform_to_ctrl for finger parenting."""
    side = system["side"]
    arm_root = parent_edit_bone

    if system.get("shoulder") and system["shoulder"] in bone_data:
        shoulder_edit_bone = _new_control_bone(
            edit_bones,
            f"Arm_Shoulder_Ctrl_{side}",
            bone_data[system["shoulder"]],
            "arm",
            parent_edit_bone,
        )
        deform_to_ctrl[system["shoulder"]] = shoulder_edit_bone
        arm_root = shoulder_edit_bone

    upper_arm_bone = bone_data[system["upper_arm"]]
    upper_arm_edit_bone = _new_control_bone(
        edit_bones,
        f"Arm_Upper_Ctrl_{side}",
        upper_arm_bone,
        "arm",
        arm_root,
    )
    deform_to_ctrl[system["upper_arm"]] = upper_arm_edit_bone

    forearm_bone = bone_data[system["forearm"]]
    forearm_edit_bone = _new_control_bone(
        edit_bones,
        f"Arm_Lower_Ctrl_{side}",
        forearm_bone,
        "arm",
        upper_arm_edit_bone,
        _connected(forearm_bone["head"], upper_arm_bone["tail"]),
    )
    deform_to_ctrl[system["forearm"]] = forearm_edit_bone

    hand_bone = bone_data[system["hand"]]
    hand_edit_bone = _new_control_bone(
        edit_bones,
        f"Arm_Hand_Ctrl_{side}",
        hand_bone,
        "arm",
        forearm_edit_bone,
        _connected(hand_bone["head"], forearm_bone["tail"]),
    )
    deform_to_ctrl[system["hand"]] = hand_edit_bone


def _build_leg_system(
    edit_bones: bpy.types.ArmatureEditBones,
    system: SystemDict,
    bone_data: BoneDataDict,
    parent_edit_bone: bpy.types.EditBone,
) -> None:
    """Build leg IK control bones with a reverse-foot roll pivot chain.

    Leg_IK (master), Leg_Pole, and all foot pivots are parented to Root.
    The reverse foot pivot chain ends at Leg_Foot which is the actual leg IK target.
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
        f"Leg_IK_Ctrl_{side}",
        foot_bone["head"],
        foot_horiz_tail,
        0.0,
        root_edit_bone,
    )
    ball_edit_bone = _new_edit_bone(
        edit_bones,
        f"Leg_Roll_Ctrl_{side}",
        ball_pos,
        ball_pos + pivot_up,
        0.0,
        leg_target_edit_bone,
    )
    _new_control_bone(
        edit_bones, f"Leg_Foot_Ctrl_{side}", foot_bone, "leg", ball_edit_bone
    )

    if has_toe:
        _new_control_bone(
            edit_bones, f"Leg_Ball_Ctrl_{side}", toe_bone, "leg", leg_target_edit_bone
        )

    pole = _calc_pole_pos(
        upper_leg_bone["head"], upper_leg_bone["tail"], lower_leg_bone["tail"]
    )
    pole_name = f"Leg_Pole_Ctrl_{side}"
    pole_parent = _new_edit_bone(
        edit_bones,
        mechanism_name(pole_name),
        pole,
        pole + mathutils.Vector((0.0, 0.01, 0.0)),
        0.0,
        root_edit_bone,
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
    """Build neck and head FK control bones."""
    neck_edit_bone = None
    if system.get("neck") and system["neck"] in bone_data:
        neck_edit_bone = _new_control_bone(
            edit_bones,
            "Head_Neck_Ctrl",
            bone_data[system["neck"]],
            "head",
            parent_edit_bone,
        )
        _square_to_midline(neck_edit_bone)
    if system["head"] in bone_data:
        head_edit_bone = _new_control_bone(
            edit_bones,
            "Head_Ctrl",
            bone_data[system["head"]],
            "head",
            neck_edit_bone or parent_edit_bone,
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
            _finger_ctrl_name(system, i),
            bone,
            "finger",
            prev_edit_bone,
            prev_bone is not None and _connected(bone["head"], prev_bone["tail"]),
        )
        prev_edit_bone, prev_bone = control_edit_bone, bone


def _chain_roll_reference(direction: mathutils.Vector) -> mathutils.Vector:
    """Return the axis a chain's controls point their Z at, the character's front unless the chain starts out pointing front or back, then up."""
    front = mathutils.Vector((0.0, -1.0, 0.0))
    if abs(direction.normalized().dot(front)) > math.cos(math.radians(45.0)):
        return mathutils.Vector((0.0, 0.0, 1.0))
    return front


def _build_chain_system(
    edit_bones: bpy.types.ArmatureEditBones,
    system: SystemDict,
    bone_data: BoneDataDict,
) -> None:
    """Build a chain's FK controls, one per joint each hanging from the one before, squared to the midline when the chain lies on it."""
    chain = [name for name in system.get("chain") or [] if name in bone_data]
    if not chain:
        return
    root = bone_data[chain[0]]
    reference = _chain_roll_reference(root["tail"] - root["head"])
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
        edit_bone = _new_edit_bone(
            edit_bones,
            chain_control_name(bone_name),
            bone["head"],
            bone["tail"],
            0.0,
            previous_edit_bone,
            previous_bone is not None
            and _connected(bone["head"], previous_bone["tail"]),
        )
        edit_bone.align_roll(reference)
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
        pairs = [("Spine_Chest_Ctrl", vertebrae[-1] if vertebrae else None)]
    elif system_type == "arm":
        pairs = [
            (f"Arm_Shoulder_Ctrl_{side}", system.get("shoulder")),
            (f"Arm_Upper_Ctrl_{side}", system.get("upper_arm")),
            (f"Arm_Lower_Ctrl_{side}", system.get("forearm")),
            (f"Arm_Hand_Ctrl_{side}", system.get("hand")),
        ]
    elif system_type == "leg":
        pairs = [
            (f"Leg_Foot_Ctrl_{side}", system.get("foot")),
            (f"Leg_Ball_Ctrl_{side}", system.get("toe")),
        ]
    elif system_type == "head":
        pairs = [
            ("Head_Neck_Ctrl", system.get("neck")),
            ("Head_Ctrl", system.get("head")),
        ]
    elif system_type == "finger":
        pairs = [
            (_finger_ctrl_name(system, i), bone_name)
            for i, bone_name in enumerate(system.get("chain") or [])
        ]
    elif system_type == "chain":
        pairs = [
            (chain_control_name(bone_name), bone_name)
            for bone_name in system.get("chain") or []
        ]
    return [(control, bone) for control, bone in pairs if bone]


def palm_name(first_joint: str) -> str:
    """Return the name of the palm bone that reaches for a digit's first joint, as the rigorous spec writes it."""
    words = first_joint.split("_")
    last = len(words) - 1 - (words[-1] in ("L", "R"))
    if words[last].startswith("Joint"):
        words[last] = "Palm"
    else:
        words.insert(last + 1, "Palm")
    return "_".join(words)


def _palms(systems: list[SystemDict]) -> list[tuple[str, str, str]]:
    """Return (palm, first joint, first control) for every digit, whether or not the skeleton has its palm."""
    return [
        (palm_name(chain[0]), chain[0], _finger_ctrl_name(system, 0))
        for system in systems
        if system.get("type") == "finger" and (chain := system.get("chain"))
    ]


PALM_BONE = re.compile(r"_Palm(_[LR])?$")
DRIVEN_BONE = re.compile(
    r"^(?P<owner>.+)_(?P<word>Twist|Blend)(?P<number>\d*)(?P<side>_[LR])?$"
)


def driven_bone(name: str) -> tuple[str, str, int] | None:
    """Return the bone a rigorous twist or blend bone follows, its word and its number, or None for any other bone."""
    match = DRIVEN_BONE.match(name)
    if match is None:
        return None
    owner = match["owner"] + (match["side"] or "")
    return owner, match["word"], int(match["number"] or 1)


def is_driven(name: str) -> bool:
    """Return whether a bone is a rigorous twist, blend or palm bone, which follows the limb rather than leading it."""
    return driven_bone(name) is not None or PALM_BONE.search(name) is not None


def interpolation_bone(name: str) -> bool:
    """Return whether a bone belongs to rigorous's twist, blend and palm bones, a twist chain's end joint included."""
    return is_driven(re.sub(r"_End(?=_[LR]$|$)", "", name))


SEGMENT_WORDS: frozenset[str] = frozenset({"Upper", "Lower"})


def limb_end_of_blend(name: str) -> str | None:
    """Return the hand or foot a wrist or ankle blend bone follows, or None for any other bone."""
    found = driven_bone(name)
    if found is None or found[1] != "Blend" or segment_word(found[0]) in SEGMENT_WORDS:
        return None
    return found[0]


def blend_mechanism_names(blend: str) -> tuple[str, str]:
    """Return the hidden bones that turn a wrist or ankle blend about its limb, the one it copies and the one it aims at."""
    base, side = re.match(r"^(.*?)(_[LR])?$", blend).groups()
    side = side or ""
    return f"{base}{MECHANISM_SUFFIX}{side}", f"{base}_Aim{MECHANISM_SUFFIX}{side}"


def segment_word(owner: str) -> str:
    """Return the part a limb bone plays, `Upper` for `Arm_Upper_L` or `Leg2_Upper2_R`."""
    words = [word for word in owner.split("_") if word not in ("L", "R")]
    return words[-1].rstrip("0123456789")


def twist_share(number: int, count: int) -> float:
    """Return how far along its segment the `number`th of `count` twist bones takes the twist, as rigorous keys it."""
    return (number - 0.5) / count


def twist_step(number: int, count: int, upper: bool) -> float:
    """Return how far the `number`th of `count` chained twist bones turns past the bone it hangs from, an upper segment's first turning back against the segment's own twist."""
    above = (1.0 if upper else 0.0) if number == 1 else twist_share(number - 1, count)
    return twist_share(number, count) - above


def blend_twist(segment: str, twists: int) -> float:
    """Return the share of its bone's twist a blend bone takes, `twists` counting the twist bones of the segment meeting its joint, an elbow's or knee's half of its lower segment's."""
    if twists == 0 or segment == "Lower":
        return 0.5
    quarter = 0.25 / twists
    return quarter if segment == "Upper" else 1.0 - quarter


RESERVED_SYSTEMS: frozenset[str] = frozenset({"Spine", "Head", "Arm", "Leg", "Root"})
CHAIN_JOINT = re.compile(
    r"^(?P<system>(?P<word>[A-Z][a-z]+)(?:[1-9]\d*)?)_Joint(?P<number>[1-9]\d*)?(?:_(?P<side>[LR]))?$"
)


def chain_joint(name: str) -> tuple[str, str | None, int] | None:
    """Return the system, side and number of a rigorous chain's joint, like `Tail_Joint2`, or None for any other bone."""
    match = CHAIN_JOINT.match(name)
    if match is None or match["word"] in RESERVED_SYSTEMS or "hitbox" in name.lower():
        return None
    return match["system"], match["side"], int(match["number"] or 1)


def find_chains(
    parents: dict[str, str | None], claimed: set[str] = frozenset()
) -> list[SystemDict]:
    """Return a chain system for each chain the bone names spell out, its joints from the root and the bone it hangs from."""
    joints: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for name in parents:
        found = chain_joint(name)
        if found is not None and name not in claimed:
            system, side, number = found
            joints.setdefault((system, side or ""), []).append((number, name))
    chains = []
    for (system, side), numbered in sorted(joints.items()):
        chain = [name for _, name in sorted(numbered)]
        chains.append(
            {
                "type": "chain",
                "name": system,
                "side": side or None,
                "parent": parents.get(chain[0]),
                "chain": chain,
            }
        )
    return chains


def with_chains(
    systems: list[SystemDict], skeleton: bpy.types.Object
) -> list[SystemDict]:
    """Return the systems with a chain system for each chain the skeleton's names spell out, in place of any found before."""
    kept = [system for system in systems if system.get("type") != "chain"]
    parents = {
        bone.name: bone.parent.name if bone.parent else None
        for bone in skeleton.data.bones
    }
    return kept + find_chains(parents, extract_bone_names(kept))


def chain_control_name(bone_name: str) -> str:
    """Return the control of a chain's joint, `Pocket_Joint_Ctrl_L` for `Pocket_Joint_L`."""
    base, side = re.match(r"^(.*?)(_[LR])?$", bone_name).groups()
    return f"{base}{CONTROL_SUFFIX}{side or ''}"


def _followed(name: str, parents: dict[str, str | None]) -> str | None:
    """Return the bone a twist or blend bone follows, else the bone's parent."""
    found = driven_bone(name)
    return found[0] if found and found[0] in parents else parents.get(name)


def followed_limb(name: str | None, parents: dict[str, str | None]) -> str | None:
    """Return the bone a bone moves with, the one a twist or blend bone follows and the hand a palm hangs from, or the bone itself."""
    seen = set()
    while name is not None and is_driven(name) and name not in seen:
        seen.add(name)
        name = _followed(name, parents)
    return name


def _anchor(name: str, parents: dict[str, str | None], claimed: set[str]) -> str | None:
    """Return the claimed bone an unclaimed bone's skin goes with, reached through the bones each one follows."""
    seen = set()
    while name is not None and name not in claimed and name not in seen:
        seen.add(name)
        name = _followed(name, parents)
    return name


def owned_bones(
    bone_name: str, parents: dict[str, str | None], claimed: set[str]
) -> set[str]:
    """Return the bone and the bones no system claims whose skin goes with it, never reaching past another claimed bone."""
    if bone_name not in parents:
        return set()
    claimed = set(claimed) | {bone_name}
    return {bone_name} | {
        name
        for name in parents
        if name not in claimed and _anchor(name, parents, claimed) == bone_name
    }


def midline_axes(
    head: Sequence[float], tail: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return a midline control's head, tail and Z axis on X = 0, rolled so its X axis is the character's left, or None for a bone across the midline."""
    head = np.array(head, dtype=float)
    tail = np.array(tail, dtype=float)
    head[0] = tail[0] = 0.0
    along = tail - head
    if np.linalg.norm(along) < 1e-6:
        return None
    z_axis = np.cross((1.0, 0.0, 0.0), along)
    return head, tail, z_axis / np.linalg.norm(z_axis)


def on_midline(head: Sequence[float], tail: Sequence[float], tolerance: float) -> bool:
    """Return whether a bone lies within the tolerance of X = 0 at both ends."""
    return abs(head[0]) <= tolerance and abs(tail[0]) <= tolerance


def _driven_deform_bones(systems: list[SystemDict]) -> dict[str, str]:
    """Return each control mapped to the deform bone it drives through Copy Transforms."""
    driven = {}
    for system in systems:
        if system["type"] == "spine":
            if system.get("pelvis"):
                driven["Spine_Hips_Ctrl"] = system["pelvis"]
        else:
            driven.update(_followed_bones(system))
    return driven


def build_control_bones(
    armature_data: bpy.types.Armature,
    systems: list[SystemDict],
    bone_data: BoneDataDict,
    mode: str = BUILD_MODE_STRICT,
) -> None:
    """Build the controls, give each driven deform bone the control's frame (strict) or an offset bone (loose), end each palm on its digit and lay each wrist and ankle blend's hidden bones along its limb."""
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
    deform_to_ctrl = {}

    for system in systems:
        if system["type"] == "spine":
            hips_edit_bone, chest_edit_bone, deform_to_ctrl = _build_spine_system(
                edit_bones, system, bone_data, root_edit_bone
            )
            break

    for system in systems:
        system_type = system["type"]
        if system_type == "arm":
            _build_arm_system(
                edit_bones, system, bone_data, chest_edit_bone, deform_to_ctrl
            )
        elif system_type == "leg":
            parent_edit_bone = (
                hips_edit_bone
                or deform_to_ctrl.get(system.get("parent"))
                or chest_edit_bone
            )
            _build_leg_system(edit_bones, system, bone_data, parent_edit_bone)
        elif system_type == "head":
            _build_head_system(edit_bones, system, bone_data, chest_edit_bone)

    for system in systems:
        if system["type"] == "finger":
            parent_edit_bone = (
                deform_to_ctrl.get(system.get("parent")) or chest_edit_bone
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
        if mode == BUILD_MODE_LOOSE or not _on_its_bone(
            control_edit_bone, deform_edit_bone
        ):
            _new_edit_bone(
                edit_bones,
                mechanism_name(control_name),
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
    for name in [edit_bone.name for edit_bone in edit_bones]:
        end_edit_bone = edit_bones.get(limb_end_of_blend(name) or "")
        limb_edit_bone = end_edit_bone.parent if end_edit_bone else None
        if limb_edit_bone is None:
            continue
        limb = end_edit_bone.head - limb_edit_bone.head
        if limb.length < 1e-6:
            continue
        tail = end_edit_bone.head + limb.normalized() * edit_bones[name].length
        for mechanism, parent_edit_bone in zip(
            blend_mechanism_names(name), (limb_edit_bone, end_edit_bone)
        ):
            _new_edit_bone(
                edit_bones, mechanism, end_edit_bone.head, tail, 0.0, parent_edit_bone
            ).align_roll(limb_edit_bone.z_axis)


def _on_its_bone(
    control_edit_bone: bpy.types.EditBone, deform_edit_bone: bpy.types.EditBone
) -> bool:
    """Return whether a control lies along the deform bone it drives, so the bone can take its frame without moving."""
    return (control_edit_bone.head - deform_edit_bone.head).length < 1e-6 and (
        control_edit_bone.y_axis.angle(deform_edit_bone.y_axis, math.pi) < 1e-4
    )


def _parent_chains(
    edit_bones: bpy.types.ArmatureEditBones,
    systems: list[SystemDict],
    root_edit_bone: bpy.types.EditBone,
) -> None:
    """Hang each chain's first control from the control that moves the bone the chain hangs from, the limb a twist or blend bone follows, else from that bone."""
    parents = {
        edit_bone.name: edit_bone.parent.name if edit_bone.parent else None
        for edit_bone in edit_bones
    }
    controls = {
        deform: control for control, deform in _driven_deform_bones(systems).items()
    }
    for system in systems:
        chain = system.get("chain") or []
        if system["type"] != "chain" or not chain:
            continue
        first = edit_bones.get(chain_control_name(chain[0]))
        if first is None:
            continue
        limb = followed_limb(system.get("parent"), parents)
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
    """Return the control bone name for a given hitbox deform bone, Ctrl before its side."""
    match = re.match(r"^(.*?)([._][LRlr])$", bone_name)
    if match:
        return f"{match[1]}{CONTROL_SUFFIX}{match[2]}"
    return f"{bone_name}{CONTROL_SUFFIX}"


def build_hitbox_control_bones(
    armature_data: bpy.types.Armature,
    hitbox_bone_data: BoneDataDict,
) -> None:
    """Create a Hitbox control bone for each hitbox bone, parented to Root_Ctrl."""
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
    """Expose a 'Show Hitbox Control' checkbox on Root_Ctrl and drive hitbox control visibility from it."""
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
    pelvis_name = "Spine_Pelvis_Ctrl"
    if pelvis_name in pose_bones:
        _assign_shape(pose_bones[pelvis_name], pelvis_hips_shape, (2.0, 2.0, 2.0))
        _bone_color(pose_bones[pelvis_name], dracula.PURPLE)
    hips_name = "Spine_Hips_Ctrl"
    if hips_name in pose_bones:
        _assign_shape(pose_bones[hips_name], pelvis_hips_shape, (3.5, -3.5, 3.5))
        _bone_color(pose_bones[hips_name], dracula.PURPLE)
    chest_name = "Spine_Chest_Ctrl"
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
    shoulder_name = f"Arm_Shoulder_Ctrl_{side}"
    if shoulder_name in pose_bones:
        _assign_shape(
            pose_bones[shoulder_name], shapes.get("arc") or shapes["circle"], 1.2
        )
        _bone_color(pose_bones[shoulder_name], color)
    for name in (
        f"Arm_Upper_Ctrl_{side}",
        f"Arm_Hand_Ctrl_{side}",
    ):
        if name in pose_bones:
            _assign_shape(pose_bones[name], shapes["circle"], 0.4)
            _bone_color(pose_bones[name], color)
    forearm_name = f"Arm_Lower_Ctrl_{side}"
    if forearm_name in pose_bones:
        _assign_shape(pose_bones[forearm_name], shapes["circle"], 0.3)
        _bone_color(pose_bones[forearm_name], color)


def _setup_leg_pose(
    skeleton: bpy.types.Object,
    system: SystemDict,
    shapes: dict[str, bpy.types.Object | None],
) -> None:
    """Reverse foot pivot chain, IK leg constraint, knee swivel. Mechanism bones hidden."""
    pose_bones = skeleton.pose.bones
    side = system["side"]
    color = _side_color(side)

    leg_target_name = f"Leg_IK_Ctrl_{side}"
    if leg_target_name in pose_bones:
        _assign_shape(
            pose_bones[leg_target_name],
            shapes.get("headphone") or shapes["sphere"],
            0.1,
        )
        _bone_color(pose_bones[leg_target_name], color)
    ball_name = f"Leg_Roll_Ctrl_{side}"
    if ball_name in pose_bones:
        lollipop = shapes.get("lollipop")
        if lollipop is not None:
            _assign_shape(pose_bones[ball_name], lollipop, 0.1)
        else:
            _assign_shape(pose_bones[ball_name], shapes["diamond"], 0.03)
            pose_bones[ball_name].custom_shape_translation = (0.0, 0.1, 0.0)
        _bone_color(pose_bones[ball_name], color)
    toe_name = f"Leg_Ball_Ctrl_{side}"
    if toe_name in pose_bones:
        _assign_shape(
            pose_bones[toe_name], shapes.get("headphone") or shapes["sphere"], 0.06
        )
        _bone_color(pose_bones[toe_name], color)
    leg_pole_name = f"Leg_Pole_Ctrl_{side}"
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

    ik_target_name = f"Leg_Foot_Ctrl_{side}"
    if ik_target_name in pose_bones:
        pose_bones[ik_target_name].bone.hide = True


def _setup_head_pose(
    skeleton: bpy.types.Object, shapes: dict[str, bpy.types.Object | None]
) -> None:
    """Neck and head as purple circles (central controls), head slightly larger."""
    pose_bones = skeleton.pose.bones
    neck_name = "Head_Neck_Ctrl"
    if neck_name in pose_bones:
        _assign_shape(
            pose_bones[neck_name], shapes.get("headphone") or shapes["circle"], 1.15
        )
        _bone_color(pose_bones[neck_name], dracula.PURPLE)
    head_name = "Head_Ctrl"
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
    """Finger FK bones colored by side: left=yellow, right=green."""
    pose_bones = skeleton.pose.bones
    color = _side_color(system["side"])
    for i in range(len(system.get("chain") or [])):
        control_name = _finger_ctrl_name(system, i)
        if control_name in pose_bones:
            _assign_shape(
                pose_bones[control_name], shapes["circle"], 0.5 if i == 0 else 0.3
            )
            _bone_color(pose_bones[control_name], color)


def _setup_chain_pose(
    skeleton: bpy.types.Object,
    system: SystemDict,
    shapes: dict[str, bpy.types.Object | None],
) -> None:
    """Chain FK bones as swivels colored by side."""
    pose_bones = skeleton.pose.bones
    color = _side_color(system.get("side"))
    for bone_name in system.get("chain") or []:
        control_name = chain_control_name(bone_name)
        if control_name in pose_bones:
            _assign_shape(
                pose_bones[control_name], shapes.get("swivel") or shapes["sphere"], 0.3
            )
            _bone_color(pose_bones[control_name], color)


def setup_control_rig_pose(
    skeleton: bpy.types.Object,
    systems: list[SystemDict],
    shapes: dict[str, bpy.types.Object | None],
) -> None:
    """Apply custom shapes, colors, and constraints to all control bones."""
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
    skeleton: bpy.types.Object, bone_name: str, claimed: set[str]
) -> set[str]:
    """Return the bone and the bones no system claims whose skin goes with it."""
    parents = {
        bone.name: bone.parent.name if bone.parent else None
        for bone in skeleton.data.bones
    }
    return owned_bones(bone_name, parents, claimed)


def _on_midline(vector: mathutils.Vector) -> mathutils.Vector:
    return mathutils.Vector((0.0, vector.y, vector.z))


def _control_fits(
    skeleton: bpy.types.Object, systems: list[SystemDict], skin: Skin
) -> dict[str, ControlFit]:
    """Return where each control's shape should sit on the skin, by its role."""
    bones = skeleton.data.bones
    claimed = extract_bone_names(systems)

    def owned(*names: str | None) -> frozenset[str]:
        return frozenset().union(
            *(_owned_by(skeleton, name, claimed) for name in names if name)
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
                for name in (*system["chain"], palm_name(system["chain"][0]))
                if name in bones
            )
    digits = {name: names for names in held.values() for name in names}
    for system in systems:
        system_type = system["type"]
        if system_type == "arm":
            side = system["side"]
            ring(f"Arm_Upper_Ctrl_{side}", (0.5, 0.6, 0.7, 0.8), system["upper_arm"])
            ring(f"Arm_Lower_Ctrl_{side}", (0.5,), system["forearm"])
            ring(f"Arm_Hand_Ctrl_{side}", (0.25,), system["hand"])
            shoulder = bones.get(f"Arm_Shoulder_Ctrl_{side}")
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
            foot = bones.get(f"Leg_IK_Ctrl_{side}")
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
                toe = bones.get(f"Leg_Ball_Ctrl_{side}")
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
                roll = bones.get(f"Leg_Roll_Ctrl_{side}")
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
            neck = bones.get("Head_Neck_Ctrl")
            upper_arms = [bones.get(arm["upper_arm"]) for arm in arms]
            upper_arms = [bone for bone in upper_arms if bone is not None]
            if neck is not None:
                frame = neck.matrix_local.to_3x3()
                shoulders = (
                    (upper_arms[0].head_local - upper_arms[-1].head_local).length / 2.0
                    if len(upper_arms) > 1
                    else 3.0 * neck.length
                )
                fits[neck.name] = ControlFit(
                    (neck.head_local.lerp(neck.tail_local, NECK_FIT_HEIGHT),),
                    -frame.col[2],
                    frame.col[0],
                    frozenset(),
                    ControlShape.HEADPHONE,
                    span=shoulders,
                    mirror=True,
                )
            head = bones.get("Head_Ctrl")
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
                ring(_finger_ctrl_name(system, i), (0.5,), bone_name, rivals=rivals)
        elif system_type == "chain":
            for bone_name in system.get("chain") or []:
                ring(
                    chain_control_name(bone_name),
                    (0.5,),
                    bone_name,
                    shape=ControlShape.SWIVEL,
                )
        elif system_type == "spine":
            vertebrae = system.get("vertebrae") or []
            chest = bones.get("Spine_Chest_Ctrl")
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
                    ("Spine_Pelvis_Ctrl", 1.25),
                    ("Spine_Hips_Ctrl", 1.1),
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


NECK_FIT_HEIGHT = 0.75  # fraction of the neck the headphone wraps behind, high enough to clear the shoulders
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


def _build_control_to_deform_map(systems: list[SystemDict]) -> dict[str, str]:
    """Build a mapping from every control bone name to its corresponding deform bone name."""
    mapping = {}
    for system in systems:
        system_type = system["type"]
        if system_type == "spine":
            pelvis = system.get("pelvis")
            if pelvis:
                mapping["Spine_Pelvis_Ctrl"] = pelvis
                mapping["Spine_Hips_Ctrl"] = pelvis
            vertebrae = system.get("vertebrae") or []
            if vertebrae:
                mapping["Spine_Chest_Ctrl"] = vertebrae[-1]
        elif system_type == "arm":
            side = system["side"]
            if system.get("shoulder"):
                mapping[f"Arm_Shoulder_Ctrl_{side}"] = system["shoulder"]
            mapping[f"Arm_Upper_Ctrl_{side}"] = system["upper_arm"]
            mapping[f"Arm_Lower_Ctrl_{side}"] = system["forearm"]
            mapping[f"Arm_Hand_Ctrl_{side}"] = system["hand"]
        elif system_type == "leg":
            side = system["side"]
            mapping[f"Leg_IK_Ctrl_{side}"] = system["foot"]
            mapping[f"Leg_Foot_Ctrl_{side}"] = system["foot"]
            if system.get("toe"):
                mapping[f"Leg_Roll_Ctrl_{side}"] = system["toe"]
                mapping[f"Leg_Ball_Ctrl_{side}"] = system["toe"]
        elif system_type == "head":
            if system.get("neck"):
                mapping["Head_Neck_Ctrl"] = system["neck"]
            mapping["Head_Ctrl"] = system["head"]
        elif system_type == "finger":
            for i, bone_name in enumerate(system.get("chain") or []):
                mapping[_finger_ctrl_name(system, i)] = bone_name
        elif system_type == "chain":
            mapping.update(_followed_bones(system))
    return mapping


SHOW_INFLUENCE_PROPERTY_NAME: str = "yello_show_influence"


def influence_shown(skeleton: bpy.types.Object) -> bool:
    """Return whether the armature tints the skin its active control moves."""
    return bool(skeleton.data.get(SHOW_INFLUENCE_PROPERTY_NAME))


def control_influence_bones(systems: list[SystemDict], control_name: str) -> set[str]:
    """Return the deform bones whose skin a control moves directly."""
    for system in systems:
        side = system.get("side")
        if system["type"] == "leg" and control_name.endswith(f"_{side}"):
            if control_name.startswith("Leg_Pole_Ctrl"):
                return {system["upper_leg"], system["lower_leg"]}
            if control_name.startswith(
                ("Leg_IK_Ctrl", "Leg_Foot_Ctrl", "Leg_Roll_Ctrl")
            ):
                return {name for name in (system["foot"], system.get("toe")) if name}
        elif system["type"] == "spine" and control_name == "Spine_Chest_Ctrl":
            vertebrae = system.get("vertebrae") or []
            return set(vertebrae[1:] or vertebrae)
    deform = _build_control_to_deform_map(systems).get(control_name)
    return {deform} if deform else set()


def control_influence(
    skeleton: bpy.types.Object, systems: list[SystemDict], control_name: str
) -> frozenset[str]:
    """Return the deform bones whose skin a control moves, with the descendants no system claims."""
    claimed = extract_bone_names(systems)
    return frozenset().union(
        *(
            _owned_by(skeleton, name, claimed)
            for name in control_influence_bones(systems, control_name)
        )
    )


def _rest_bone_world(
    armature: bpy.types.Object, bone_name: str | None
) -> tuple[mathutils.Vector, mathutils.Vector] | None:
    """Return the rest-pose world head and tail of a bone, or None if missing."""
    if bone_name is None:
        return None
    bone = armature.data.bones.get(bone_name)
    if bone is None:
        return None
    matrix = armature.matrix_world
    return matrix @ bone.head_local, matrix @ bone.tail_local


def _measure_leg_length(
    armature: bpy.types.Object, systems: list[SystemDict] | None
) -> float | None:
    """Return the rest-pose upper plus lower leg length in world units.

    Leg length is a proportion-stable measure of a character's overall size,
    used to normalize the source skeleton's scale onto the target rig.
    """
    for system in systems or []:
        if system.get("type") != "leg":
            continue
        total = 0.0
        for key in ("upper_leg", "lower_leg"):
            endpoints = _rest_bone_world(armature, system.get(key))
            if endpoints:
                total += (endpoints[1] - endpoints[0]).length
        if total > 0.0:
            return total
    return None


def apply_armature_stored_lengths(armature: bpy.types.Object) -> int:
    """Give an armature's bones the lengths rigorous stores on them, through edit mode, and return how many carry one."""
    if not any(LENGTH_PROPERTY in bone for bone in armature.data.bones):
        return 0
    previous_active = bpy.context.view_layer.objects.active
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    stored = apply_stored_lengths(
        armature.data.edit_bones, max(armature.matrix_world.to_scale())
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    if previous_active is not None:
        bpy.context.view_layer.objects.active = previous_active
    return len(stored)


def _create_source_pole_bones(
    source: bpy.types.Object, source_systems: list[SystemDict]
) -> dict[str, str]:
    """Create rest-positioned pole helper bones on the source armature.

    Each helper sits at the knee's pole position and is parented to the knee
    bone so it moves rigidly with the leg. Returns a mapping of side to bone
    name. The source armature is deleted after retargeting, so these helpers
    are temporary.
    """
    computations = {}
    for system in source_systems:
        if system.get("type") != "leg":
            continue
        upper = _rest_bone_world(source, system.get("upper_leg"))
        lower = _rest_bone_world(source, system.get("lower_leg"))
        if not upper or not lower:
            continue
        pole_world = _calc_pole_pos(upper[0], lower[0], lower[1])
        computations[system.get("side", "L")] = (pole_world, system.get("lower_leg"))
    if not computations:
        return {}

    inverse = source.matrix_world.inverted()
    previous_active = bpy.context.view_layer.objects.active
    bpy.context.view_layer.objects.active = source
    bpy.ops.object.mode_set(mode="EDIT")
    poles = {}
    edit_bones = source.data.edit_bones
    for side, (pole_world, knee_bone_name) in computations.items():
        head_local = inverse @ pole_world
        name = f"Retarget_Pole_{side}"
        edit_bone = edit_bones.new(name)
        edit_bone.head = head_local
        edit_bone.tail = head_local + mathutils.Vector((0.0, 0.0, 0.1))
        edit_bone.use_deform = False
        knee = edit_bones.get(knee_bone_name)
        if knee is not None:
            edit_bone.parent = knee
        poles[side] = name
    bpy.ops.object.mode_set(mode="OBJECT")
    if previous_active is not None:
        bpy.context.view_layer.objects.active = previous_active
    return poles


def _create_retarget_bones(
    target: bpy.types.Object,
    source: bpy.types.Object,
    source_systems: list[SystemDict],
) -> dict[str, str]:
    """Add temporary source bones that follow its skeleton in the target controls' frames, keyed by control name."""
    source_inverse = source.matrix_world.inverted()
    to_source = source_inverse.to_3x3() @ target.matrix_world.to_3x3()
    target_bones = target.data.bones
    previous_active = bpy.context.view_layer.objects.active
    bpy.context.view_layer.objects.active = source
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = source.data.edit_bones
    helpers = {}

    def add_helper(control_name, parent_name, head, tail, z_axis):
        parent = edit_bones.get(parent_name)
        if parent is None or control_name not in target_bones:
            return
        name = f"Retarget_{control_name.replace(CONTROL_SUFFIX, '')}"
        edit_bone = edit_bones.new(name)
        edit_bone.head, edit_bone.tail = head, tail
        edit_bone.align_roll(z_axis)
        edit_bone.use_deform = False
        edit_bone.parent = parent
        helpers[control_name] = name

    for system in source_systems:
        system_type = system.get("type")
        pelvis_name = system.get("pelvis")
        if system_type == "spine" and pelvis_name and pelvis_name in edit_bones:
            hips_bone = target_bones.get("Spine_Hips_Ctrl")
            if hips_bone is not None:
                hips_frame = to_source @ hips_bone.matrix_local.to_3x3()
                head = edit_bones[pelvis_name].head.copy()
                add_helper(
                    "Spine_Hips_Ctrl",
                    pelvis_name,
                    head,
                    head + hips_frame.col[1] * hips_bone.length,
                    hips_frame.col[2].normalized(),
                )
        if system_type not in CONTROL_ROLL_REFERENCES:
            continue
        reference = (
            to_source @ mathutils.Vector(CONTROL_ROLL_REFERENCES[system_type])
        ).normalized()
        left = (to_source @ mathutils.Vector((1.0, 0.0, 0.0))).normalized()
        for control_name, source_bone in _followed_bones(system):
            if source_bone in edit_bones:
                bone = edit_bones[source_bone]
                along = bone.tail - bone.head
                z_axis = reference
                squared = along - along.dot(left) * left
                if system_type in ("spine", "head") and squared.length > 1e-6:
                    # Squared to the midline as the target's control is.
                    along, z_axis = squared, left.cross(squared).normalized()
                add_helper(
                    control_name,
                    source_bone,
                    bone.head.copy(),
                    bone.head + along,
                    z_axis,
                )

    bpy.ops.object.mode_set(mode="OBJECT")
    if previous_active is not None:
        bpy.context.view_layer.objects.active = previous_active
    return helpers


def visibility_bones(
    context: bpy.types.Context,
    matches: Callable[[bpy.types.Bone | bpy.types.EditBone], bool],
) -> list[bpy.types.EditBone | bpy.types.PoseBone]:
    """Return the matching bones whose hide flag a visibility toggle flips, edit bones in edit mode and pose bones otherwise."""
    armature = context.object
    if context.mode == "EDIT_ARMATURE":
        return [bone for bone in armature.data.edit_bones if matches(bone)]
    return [pose_bone for pose_bone in armature.pose.bones if matches(pose_bone.bone)]


def deformers_shown(context: bpy.types.Context) -> bool:
    """Return whether the active armature's deforming bones are shown, judged by the first one."""
    bones = visibility_bones(context, lambda bone: bone.use_deform)
    return bool(bones) and not bones[0].hide


def controls_shown(context: bpy.types.Context) -> bool:
    """Return whether the active armature's control rig controls are shown, judged by the first one."""
    bones = visibility_bones(context, lambda bone: CONTROL_SUFFIX in bone.name)
    return bool(bones) and not bones[0].hide


def has_control_rig(armature: bpy.types.Object) -> bool:
    """Return whether the armature carries Yello control bones."""
    return any(CONTROL_SUFFIX in bone.name for bone in armature.data.bones)


class RetargetBinding(NamedTuple):
    """A target bone that follows a source bone while retargeting."""

    target_bone: str
    source_bone: str | None
    location: bool = False
    rotation: bool = True


ROLE_FIELDS: dict[str, tuple[str, ...]] = {
    "spine": ("pelvis",),
    "arm": ("shoulder", "upper_arm", "forearm", "hand"),
    "leg": ("upper_leg", "lower_leg", "foot", "toe"),
    "head": ("neck", "head"),
}
CHAIN_FIELDS: dict[str, str] = {"spine": "vertebrae", "finger": "chain"}


def _spread_indices(count: int, total: int) -> list[int]:
    """Pick count increasing indices out of range(total), keeping both ends."""
    if count == 1:
        return [0]
    return [round(index * (total - 1) / (count - 1)) for index in range(count)]


def _pair_chains(
    source_chain: list[str], target_chain: list[str]
) -> list[tuple[str, str]]:
    """Pair two bone chains end to end, spreading the shorter over the longer."""
    if not source_chain or not target_chain:
        return []
    if len(source_chain) <= len(target_chain):
        indices = _spread_indices(len(source_chain), len(target_chain))
        return [
            (bone, target_chain[index]) for bone, index in zip(source_chain, indices)
        ]
    indices = _spread_indices(len(target_chain), len(source_chain))
    return [(source_chain[index], bone) for bone, index in zip(target_chain, indices)]


def _system_key(system: SystemDict) -> tuple[Any, Any, Any]:
    """Return what identifies a system across skeletons: type, side and finger name."""
    return system.get("type"), system.get("side"), system.get("name")


def deform_bindings(
    source_systems: list[SystemDict], target_systems: list[SystemDict]
) -> list[RetargetBinding]:
    """Bind each target deform bone to the source bone playing the same role."""
    targets = {_system_key(system): system for system in target_systems}
    bindings = []
    for source_system in source_systems:
        target_system = targets.get(_system_key(source_system))
        if target_system is None:
            continue
        system_type = source_system["type"]
        pairs = [
            (source_system.get(field), target_system.get(field))
            for field in ROLE_FIELDS.get(system_type, ())
        ]
        chain_field = CHAIN_FIELDS.get(system_type)
        if chain_field:
            pairs += _pair_chains(
                source_system.get(chain_field) or [],
                target_system.get(chain_field) or [],
            )
        pelvis = source_system.get("pelvis")
        for source_bone, target_bone in pairs:
            if source_bone and target_bone:
                bindings.append(
                    RetargetBinding(
                        target_bone, source_bone, location=source_bone == pelvis
                    )
                )
    return bindings


def control_bindings(source_systems: list[SystemDict]) -> list[RetargetBinding]:
    """Bind the control rig's controls to the source bones they stand for."""
    bindings = []
    for system in source_systems:
        system_type = system.get("type")
        side = system.get("side", "L")
        if system_type == "spine":
            bindings.append(
                RetargetBinding("Spine_Hips_Ctrl", system.get("pelvis"), location=True)
            )
            vertebrae = system.get("vertebrae") or []
            if vertebrae:
                bindings.append(RetargetBinding("Spine_Chest_Ctrl", vertebrae[-1]))
        elif system_type == "arm":
            bindings += [
                RetargetBinding(f"Arm_Shoulder_Ctrl_{side}", system.get("shoulder")),
                RetargetBinding(f"Arm_Upper_Ctrl_{side}", system.get("upper_arm")),
                RetargetBinding(f"Arm_Lower_Ctrl_{side}", system.get("forearm")),
                RetargetBinding(f"Arm_Hand_Ctrl_{side}", system.get("hand")),
            ]
        elif system_type == "leg":
            bindings += [
                RetargetBinding(
                    f"Leg_Foot_Ctrl_{side}", system.get("foot"), location=True
                ),
                RetargetBinding(f"Leg_Ball_Ctrl_{side}", system.get("toe")),
            ]
        elif system_type == "head":
            bindings += [
                RetargetBinding("Head_Neck_Ctrl", system.get("neck")),
                RetargetBinding("Head_Ctrl", system.get("head")),
            ]
        elif system_type == "finger":
            bindings += [
                RetargetBinding(_finger_ctrl_name(system, index), bone)
                for index, bone in enumerate(system.get("chain") or [])
            ]
    return bindings


def retarget_bindings(
    target: bpy.types.Object,
    source_systems: list[SystemDict],
    target_systems: list[SystemDict] | None,
) -> list[RetargetBinding]:
    """Bind the target's controls, or its deform bones without a control rig."""
    if has_control_rig(target):
        return control_bindings(source_systems)
    return deform_bindings(source_systems, target_systems or [])


def _add_retarget_constraint(
    target: bpy.types.Object,
    bone_name: str,
    source: bpy.types.Object,
    source_bone: str | None,
    location: bool = False,
    rotation: bool = True,
) -> bool:
    """Constrain a target bone to a source bone in world space until baked."""
    if source_bone is None or bone_name not in target.pose.bones:
        return False
    if source_bone not in source.pose.bones:
        return False
    pose_bone = target.pose.bones[bone_name]
    if location:
        constraint = pose_bone.constraints.new("COPY_LOCATION")
        constraint.name = RETARGET_CONSTRAINT_NAME
        constraint.target = source
        constraint.subtarget = source_bone
        constraint.target_space, constraint.owner_space = "WORLD", "WORLD"
    if rotation:
        constraint = pose_bone.constraints.new("COPY_ROTATION")
        constraint.name = RETARGET_CONSTRAINT_NAME
        constraint.target = source
        constraint.subtarget = source_bone
        constraint.target_space, constraint.owner_space = "WORLD", "WORLD"
    return True


def _match_source_scale(
    source: bpy.types.Object,
    source_systems: list[SystemDict],
    target: bpy.types.Object,
    target_systems: list[SystemDict] | None,
) -> None:
    """Scale the source uniformly so its leg length matches the target's."""
    source_length = _measure_leg_length(source, source_systems)
    target_length = _measure_leg_length(target, target_systems)
    if source_length and target_length:
        scale_factor = target_length / source_length
        source.scale = tuple(component * scale_factor for component in source.scale)
        bpy.context.view_layer.update()


def bind_to_source(
    target: bpy.types.Object,
    source: bpy.types.Object,
    source_systems: list[SystemDict],
    target_systems: list[SystemDict] | None,
) -> list[str]:
    """Constrain the target to the rescaled source for baking, returning bound bones."""
    _match_source_scale(source, source_systems, target, target_systems)
    bindings = retarget_bindings(target, source_systems, target_systems)
    if has_control_rig(target):
        helpers = _create_retarget_bones(target, source, source_systems)
        bindings = [
            binding._replace(source_bone=helpers.get(binding.target_bone))
            for binding in bindings
        ]
        pole_bones = _create_source_pole_bones(source, source_systems)
        bindings += [
            RetargetBinding(
                f"Leg_Pole_Ctrl_{side}", bone, location=True, rotation=False
            )
            for side, bone in pole_bones.items()
        ]
    constrained = []
    for binding in bindings:
        if _add_retarget_constraint(
            target,
            binding.target_bone,
            source,
            binding.source_bone,
            binding.location,
            binding.rotation,
        ):
            constrained.append(binding.target_bone)
    return constrained


def remove_retarget_constraints(target: bpy.types.Object) -> None:
    """Remove all retarget constraints previously added to the target's bones."""
    for pose_bone in target.pose.bones:
        for constraint in list(pose_bone.constraints):
            if constraint.name == RETARGET_CONSTRAINT_NAME:
                pose_bone.constraints.remove(constraint)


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
    intentional flips (e.g. Spine_Hips_Ctrl) are not overridden.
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
        f"Leg_Pole_Ctrl_{system['side']}"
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
        if pose_bone.name == "Spine_Hips_Ctrl":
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
    curve_data.resolution_u = 12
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
    hook_hips.subtarget = "Spine_Hips_Ctrl"
    hook_hips.vertex_indices_set([0, 1, 2])

    point_count = len(curve_obj.data.splines[0].bezier_points)
    last_point_start = (point_count - 1) * 3
    hook_chest = curve_obj.modifiers.new("Hook_Chest", "HOOK")
    hook_chest.object = skeleton
    hook_chest.subtarget = "Spine_Chest_Ctrl"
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


def wire_deform_constraints(
    armature: bpy.types.Object,
    systems: list[SystemDict],
    spine_curve: bpy.types.Object | None = None,
) -> None:
    """Drive the skeleton from the controls, through each control's offset bone when one exists, each palm reaching for its digit's first control and each twist and blend bone following its limb."""
    armature.data.pose_position = "POSE"
    pose_bones = armature.pose.bones
    for control_name, deform_name in _driven_deform_bones(systems).items():
        mechanism = mechanism_name(control_name)
        _add_copy_transforms(
            armature,
            deform_name,
            mechanism if mechanism in pose_bones else control_name,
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
                    constraint.xz_scale_mode = "NONE"
                _add_spine_twist(armature, vertebrae)
        elif system_type == "leg":
            side = system["side"]
            pole_name = f"Leg_Pole_Ctrl_{side}"
            lower_leg_pose_bone = pose_bones.get(system.get("lower_leg", ""))
            if lower_leg_pose_bone and pole_name in pose_bones:
                ik_chain = [k for k in ("upper_leg", "lower_leg") if system.get(k)]
                constraint = lower_leg_pose_bone.constraints.new("IK")
                constraint.name = CONTROL_RIG_CONSTRAINT_NAME
                constraint.target = armature
                constraint.subtarget = f"Leg_Foot_Ctrl_{side}"
                constraint.pole_target = armature
                constraint.pole_subtarget = pole_name
                constraint.chain_count = len(ik_chain)
                constraint.use_stretch = False
                constraint.pole_angle = _rest_pole_angle(
                    armature, system["upper_leg"], system["lower_leg"], pole_name
                )
    for palm, _, control_name in _palms(systems):
        palm_pose_bone = pose_bones.get(palm)
        mechanism = mechanism_name(control_name)
        target = mechanism if mechanism in pose_bones else control_name
        if palm_pose_bone is None or target not in pose_bones:
            continue
        constraint = palm_pose_bone.constraints.new("STRETCH_TO")
        constraint.name = CONTROL_RIG_CONSTRAINT_NAME
        constraint.target = armature
        constraint.subtarget = target
        constraint.rest_length = palm_pose_bone.bone.length
        constraint.volume = "NO_VOLUME"
        constraint.keep_axis = "SWING_Y"
    wire_driven_bones(armature)
    for bone in armature.data.bones:
        if not shown_with_controls(bone.name):
            bone.hide = True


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


def _add_spine_twist(armature: bpy.types.Object, vertebrae: list[str]) -> None:
    """Spread the chest control's twist past the hips control's evenly over the vertebrae, which Spline IK bends but never twists."""
    pose_bones = armature.pose.bones
    bones = armature.data.bones
    if "Spine_Chest_Ctrl" not in bones or "Spine_Hips_Ctrl" not in bones:
        return
    sign = hips_twist_sign(
        bones["Spine_Hips_Ctrl"].matrix_local.col[1][:3],
        bones["Spine_Chest_Ctrl"].matrix_local.col[1][:3],
    )
    share = 1.0 / len(vertebrae)
    for name in vertebrae:
        pose_bone = pose_bones.get(name)
        if pose_bone is None:
            continue
        for target, target_share in (
            ("Spine_Chest_Ctrl", share),
            ("Spine_Hips_Ctrl", sign * share),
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
    armature: bpy.types.Object, pose_bone: bpy.types.PoseBone, target: str
) -> None:
    """Swing the bone's Y halfway toward the target's tail."""
    constraint = pose_bone.constraints.new("DAMPED_TRACK")
    constraint.name = f"{CONTROL_RIG_CONSTRAINT_NAME} Blend"
    constraint.target = armature
    constraint.subtarget = target
    constraint.head_tail = 1.0
    constraint.track_axis = "TRACK_Y"
    constraint.influence = 0.5


def wire_driven_bones(armature: bpy.types.Object) -> None:
    """Drive rigorous's twist and blend bones from the bones they follow, an elbow's or knee's blend taking half its lower segment's swing and twist, a wrist's or ankle's swinging and twisting about its limb through its hidden bones."""
    pose_bones = armature.pose.bones
    driven = {
        pose_bone.name: found
        for pose_bone in pose_bones
        if (found := driven_bone(pose_bone.name)) and found[0] in pose_bones
    }

    def twists_of(owner: str) -> int:
        return sum(
            1
            for other, word, _ in driven.values()
            if other == owner and word == "Twist"
        )

    for name, (owner, word, number) in driven.items():
        pose_bone = pose_bones[name]
        segment = segment_word(owner)
        if word == "Twist" and segment == "Upper":
            _add_twist_transform(
                armature,
                pose_bone,
                f"{CONTROL_RIG_CONSTRAINT_NAME} Twist",
                owner,
                "LOCAL",
                twist_step(number, twists_of(owner), upper=True),
                "REPLACE",
            )
        elif word == "Twist":
            below = [
                child.name
                for child in pose_bones[owner].children
                if child.bone.use_deform
                and not is_driven(child.name)
                and chain_joint(child.name) is None
            ]
            if len(below) != 1:
                continue
            _add_twist_transform(
                armature,
                pose_bone,
                f"{CONTROL_RIG_CONSTRAINT_NAME} Twist",
                below[0],
                "LOCAL_OWNER_ORIENT",
                twist_step(number, twists_of(owner), upper=False),
                "REPLACE",
            )
        elif segment in SEGMENT_WORDS:
            _add_half_swing(armature, pose_bone, owner)
            _add_twist_transform(
                armature,
                pose_bone,
                f"{CONTROL_RIG_CONSTRAINT_NAME} Blend Twist",
                owner,
                "LOCAL",
                blend_twist(segment, twists_of(owner)),
                "AFTER",
            )
        else:
            limb = pose_bones[owner].parent
            pivot, aim = blend_mechanism_names(name)
            if limb is None or pivot not in pose_bones or aim not in pose_bones:
                continue
            _add_twist_transform(
                armature,
                pose_bones[pivot],
                f"{CONTROL_RIG_CONSTRAINT_NAME} Blend Twist",
                owner,
                "LOCAL_OWNER_ORIENT",
                blend_twist(segment, twists_of(limb.name)),
                "REPLACE",
            )
            _add_half_swing(armature, pose_bones[pivot], aim)
            constraint = pose_bone.constraints.new("COPY_ROTATION")
            constraint.name = f"{CONTROL_RIG_CONSTRAINT_NAME} Blend"
            constraint.target = armature
            constraint.subtarget = pivot
            constraint.target_space = "LOCAL_OWNER_ORIENT"
            constraint.owner_space = "LOCAL"


INTERPOLATION_COLLECTION_NAME: str = "Interpolation"


def collect_interpolation_bones(armature_data: bpy.types.Armature) -> int:
    """Put the twist, blend and palm bones in a bone collection of their own, so the animator can hide them together, and return how many."""
    bones = [bone for bone in armature_data.bones if interpolation_bone(bone.name)]
    if not bones:
        return 0
    collection = armature_data.collections_all.get(
        INTERPOLATION_COLLECTION_NAME
    ) or armature_data.collections.new(INTERPOLATION_COLLECTION_NAME)
    for bone in bones:
        collection.assign(bone)
    return len(bones)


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


def remove_control_rig_bones(skeleton: bpy.types.Object) -> None:
    """Remove all control bones (identified by the _Ctrl suffix), any constraints targeting them and every constraint the control rig named.

    The spine Spline IK constraint and its curve are removed too.
    Should be called in POSE mode. Internally switches to EDIT mode to delete bones,
    then returns to OBJECT mode.
    """
    control_bone_names = {
        b.name
        for b in skeleton.data.bones
        if shown_with_controls(b.name) or MECHANISM_SUFFIX in b.name
    }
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
    collection = skeleton.data.collections_all.get(INTERPOLATION_COLLECTION_NAME)
    if collection is not None:
        skeleton.data.collections.remove(collection)
    if skeleton.animation_data:
        for fcurve in list(skeleton.animation_data.drivers):
            path = fcurve.data_path
            if (
                path.startswith("pose.bones[")
                and path.split('"')[1] in control_bone_names
            ):
                skeleton.animation_data.drivers.remove(fcurve)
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
