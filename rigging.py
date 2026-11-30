import json
import logging
import math
import re
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import bmesh
import bpy
import mathutils

logger = logging.getLogger(__name__)

from . import dracula, ollama

_PROMPTS_DIR: Path = Path(__file__).parent / "prompts"
_ASSETS_DIR: Path = Path(__file__).parent / "assets"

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


def fit_bone_lengths(edit_bones: bpy.types.ArmatureEditBones) -> int:
    """Put each tail on the child its bone points at, since glTF stores no lengths and IK reaches for the tails."""
    fitted = 0
    for edit_bone in edit_bones:
        direction = edit_bone.tail - edit_bone.head
        if direction.length < 1e-9:
            continue
        aimed = [
            child
            for child in edit_bone.children
            if (child.head - edit_bone.head).length > 1e-6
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
        if edit_bone.children or parent is None:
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
        elif system_type == "finger":
            names.update(system.get("chain") or [])
    return names


def get_or_create_shape(
    name: str, create_fn: Callable[[str], bpy.types.Object]
) -> bpy.types.Object:
    """Return or create a mesh object to use as a custom bone shape.

    Any existing object of a different type (e.g. a stale Grease Pencil object
    from a previous build) is removed and recreated as a mesh.
    The caller is responsible for parenting the shape to the control rig armature.
    """
    obj = bpy.data.objects.get(name)
    if obj is not None:
        if obj.type == "MESH":
            return obj
        bpy.data.objects.remove(obj, do_unlink=True)
    return create_fn(name)


def get_or_load_shape(
    blend_name: str, display_name: str | None = None
) -> bpy.types.Object | None:
    """Return or import a named mesh object from the bundled shapes.blend file.

    blend_name is the name of the object inside shapes.blend. If display_name is
    given the loaded object is renamed to it on first import, and subsequent calls
    look up by display_name. Returns None if the object cannot be found.
    """
    name = display_name or blend_name
    obj = bpy.data.objects.get(name)
    if obj is not None:
        if obj.type == "MESH":
            return obj
        bpy.data.objects.remove(obj, do_unlink=True)
    blend_path = _ASSETS_DIR / "shapes.blend"
    with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
        if blend_name in data_from.objects:
            data_to.objects = [blend_name]
    loaded = data_to.objects[0] if data_to.objects else None
    if loaded and display_name:
        loaded.name = display_name
    return loaded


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


def _wire_shape(
    name: str, strokes: list[tuple[list[tuple[float, float, float]], bool]]
) -> bpy.types.Object:
    """Create a mesh bone-shape object built from wire edges.

    strokes: list of (points_list, cyclic) tuples where points_list is a
             sequence of (x, y, z) tuples and cyclic closes the loop.
    """
    mesh_builder = bmesh.new()
    for points, cyclic in strokes:
        verts = [mesh_builder.verts.new(coord) for coord in points]
        for i in range(len(verts) - 1):
            mesh_builder.edges.new((verts[i], verts[i + 1]))
        if cyclic and len(verts) > 1:
            mesh_builder.edges.new((verts[-1], verts[0]))
    mesh = bpy.data.meshes.new(name)
    mesh_builder.to_mesh(mesh)
    mesh_builder.free()
    return bpy.data.objects.new(name, mesh)


def create_circle_shape(name: str) -> bpy.types.Object:
    segment_count = 16
    points = [
        (
            math.cos(2 * math.pi * i / segment_count),
            0.0,
            math.sin(2 * math.pi * i / segment_count),
        )
        for i in range(segment_count)
    ]
    return _wire_shape(name, [(points, True)])


def create_box_shape(name: str) -> bpy.types.Object:
    half_size = 0.5
    coordinates = [
        (-half_size, -half_size, -half_size),
        (half_size, -half_size, -half_size),
        (half_size, half_size, -half_size),
        (-half_size, half_size, -half_size),
        (-half_size, -half_size, half_size),
        (half_size, -half_size, half_size),
        (half_size, half_size, half_size),
        (-half_size, half_size, half_size),
    ]
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    return _wire_shape(
        name, [([coordinates[a], coordinates[b]], False) for a, b in edges]
    )


def create_diamond_shape(name: str) -> bpy.types.Object:
    half_size = 0.5
    coordinates = [
        (0, half_size, 0),
        (half_size, 0, 0),
        (0, -half_size, 0),
        (-half_size, 0, 0),
        (0, 0, half_size),
        (0, 0, -half_size),
    ]
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (0, 4),
        (4, 2),
        (2, 5),
        (5, 0),
        (1, 4),
        (1, 5),
        (3, 4),
        (3, 5),
    ]
    return _wire_shape(
        name, [([coordinates[a], coordinates[b]], False) for a, b in edges]
    )


def create_sphere_shape(name: str) -> bpy.types.Object:
    """Unit sphere approximated by three orthogonal circles."""
    segment_count = 16
    xy = [
        (
            math.cos(2 * math.pi * i / segment_count),
            math.sin(2 * math.pi * i / segment_count),
            0.0,
        )
        for i in range(segment_count)
    ]
    xz = [
        (
            math.cos(2 * math.pi * i / segment_count),
            0.0,
            math.sin(2 * math.pi * i / segment_count),
        )
        for i in range(segment_count)
    ]
    yz = [
        (
            0.0,
            math.cos(2 * math.pi * i / segment_count),
            math.sin(2 * math.pi * i / segment_count),
        )
        for i in range(segment_count)
    ]
    return _wire_shape(name, [(xy, True), (xz, True), (yz, True)])


def create_square_shape(name: str) -> bpy.types.Object:
    """Unit square with crosshairs in the XZ plane."""
    points = [(-1, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)]
    return _wire_shape(
        name,
        [
            (points, True),
            ([(-1, 0, 0), (1, 0, 0)], False),
            ([(0, 0, -1), (0, 0, 1)], False),
        ],
    )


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

        pelvis_base = bone["head"]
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
    _new_edit_bone(
        edit_bones,
        f"Leg_Pole_Ctrl_{side}",
        pole,
        pole + mathutils.Vector((0.0, 0.05, 0.0)),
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
    if system["head"] in bone_data:
        _new_control_bone(
            edit_bones,
            "Head_Ctrl",
            bone_data[system["head"]],
            "head",
            neck_edit_bone or parent_edit_bone,
        )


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
    return [(control, bone) for control, bone in pairs if bone]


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
    """Build the controls, then give each driven deform bone the control's frame (strict) or an offset bone (loose)."""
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

    for control_name, deform_name in _driven_deform_bones(systems).items():
        control_edit_bone = edit_bones.get(control_name)
        deform_edit_bone = edit_bones.get(deform_name)
        if control_edit_bone is None or deform_edit_bone is None:
            continue
        if mode == BUILD_MODE_LOOSE:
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
        _assign_shape(pose_bones[chest_name], shapes["circle"], 1.6)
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
        _assign_shape(pose_bones[shoulder_name], shapes["circle"], 1.2)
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
        _assign_shape(pose_bones[leg_target_name], shapes["sphere"], 0.1)
        _bone_color(pose_bones[leg_target_name], color)
    ball_name = f"Leg_Roll_Ctrl_{side}"
    if ball_name in pose_bones:
        _assign_shape(pose_bones[ball_name], shapes["diamond"], 0.03)
        pose_bones[ball_name].custom_shape_translation = (0.0, 0.1, 0.0)
        _bone_color(pose_bones[ball_name], color)
    toe_name = f"Leg_Ball_Ctrl_{side}"
    if toe_name in pose_bones:
        _assign_shape(pose_bones[toe_name], shapes["sphere"], 0.06)
        _bone_color(pose_bones[toe_name], color)
    leg_pole_name = f"Leg_Pole_Ctrl_{side}"
    if leg_pole_name in pose_bones:
        _assign_shape(pose_bones[leg_pole_name], shapes["sphere"], 0.04)
        _bone_color(pose_bones[leg_pole_name], color)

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
        _assign_shape(pose_bones[neck_name], shapes["circle"], 1.15)
        _bone_color(pose_bones[neck_name], dracula.PURPLE)
    head_name = "Head_Ctrl"
    if head_name in pose_bones:
        _assign_shape(pose_bones[head_name], shapes["circle"], (0.6, 0.8, 0.8))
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
    return mapping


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
        for control_name, source_bone in _followed_bones(system):
            if source_bone in edit_bones:
                bone = edit_bones[source_bone]
                add_helper(
                    control_name,
                    source_bone,
                    bone.head.copy(),
                    bone.tail.copy(),
                    reference,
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
    """Scale control bone display shapes adaptively based on the skinned mesh geometry.

    For each control bone, finds the perpendicular bounding radius of the vertices
    weighted to its corresponding deform bone and uses that as the display scale.
    Bones with no weighted vertices fall back to five percent of the character's height.
    The sign on each axis is preserved so that intentional flips (e.g. Spine_Hips_Ctrl)
    are not overridden.
    """
    _POLE_CONTROL_SCALE = 0.05

    meshes = get_skinned_meshes(skeleton)
    extents = compute_mesh_bounding_extents(meshes)
    fallback_scale = extents[2] * 0.05
    control_to_deform = _build_control_to_deform_map(systems)
    pole_names = {
        f"Leg_Pole_Ctrl_{system['side']}"
        for system in systems
        if system["type"] == "leg"
    }
    for pose_bone in skeleton.pose.bones:
        if not pose_bone.custom_shape:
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
        deform_bone_name = control_to_deform.get(pose_bone.name)
        radius = (
            compute_bone_perpendicular_radius(skeleton, deform_bone_name, meshes)
            if deform_bone_name
            else None
        )
        scale = (radius if radius is not None else fallback_scale) / shape_half_extent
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
    """Drive the skeleton from the controls, through each control's offset bone when one exists."""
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
    for bone in armature.data.bones:
        if CONTROL_SUFFIX not in bone.name:
            bone.hide = True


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
    """Remove all control bones (identified by the _Ctrl suffix) and any constraints targeting them.

    The spine Spline IK constraint and its curve are removed too.
    Should be called in POSE mode. Internally switches to EDIT mode to delete bones,
    then returns to OBJECT mode.
    """
    control_bone_names = {
        b.name
        for b in skeleton.data.bones
        if CONTROL_SUFFIX in b.name or MECHANISM_SUFFIX in b.name
    }
    spine_curves = []
    for pose_bone in skeleton.pose.bones:
        for constraint in list(pose_bone.constraints):
            if _is_control_rig_spline_ik(constraint):
                curve_object = constraint.target
                if curve_object is not None and curve_object not in spine_curves:
                    spine_curves.append(curve_object)
                pose_bone.constraints.remove(constraint)
            elif getattr(constraint, "subtarget", None) in control_bone_names:
                pose_bone.constraints.remove(constraint)
    for curve_object in spine_curves:
        _remove_object(curve_object)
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
