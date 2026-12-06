"""Tints the skin the active bone moves, a control's in its color and a deforming bone's in the theme's active bone color, on armatures that ask for it."""

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import rigging

INFLUENCE_ALPHA: float = 0.55
INFLUENCE_OFFSET: float = (
    0.0005  # how far the tint floats off the skin along its normals, in object units
)
INFLUENCE_THRESHOLD: float = 0.02  # smallest share of a vertex's weight that tints it

_handle = None
_weights: dict[tuple[str, str, int], tuple[dict[str, int], np.ndarray]] = {}


def _mesh_weights(
    mesh_object: bpy.types.Object, bone_names: set[str]
) -> tuple[dict[str, int], np.ndarray]:
    """Return the mesh's bone weights, read once per mesh and vertex count."""
    key = (mesh_object.name, mesh_object.data.name, len(mesh_object.data.vertices))
    if key not in _weights:
        _weights[key] = rigging.mesh_weights(mesh_object, bone_names)
    return _weights[key]


def _visible(bone: bpy.types.Bone) -> bool:
    return not bone.hide and (
        not bone.collections
        or any(collection.is_visible_effectively for collection in bone.collections)
    )


def _active_influence(
    skeleton: bpy.types.Object,
) -> tuple[frozenset[str], tuple[float, float, float]] | None:
    """Return the bones whose skin the active bone moves and the color to tint it, or None when it moves none."""
    bone = skeleton.data.bones.active
    if bone is None or not _visible(bone):
        return None
    pose_bone = skeleton.pose.bones.get(bone.name)
    if pose_bone is None:
        return None
    if rigging.CONTROL_SUFFIX in bone.name:
        systems = rigging.load_systems(skeleton)
        if not systems:
            return None
        return rigging.control_influence(skeleton, systems, bone.name), _color(
            pose_bone
        )
    if bone.use_deform:
        theme = bpy.context.preferences.themes[0].view_3d
        return frozenset({bone.name}), tuple(theme.bone_pose_active)
    return None


def _color(pose_bone: bpy.types.PoseBone) -> tuple[float, float, float]:
    for color in (pose_bone.color, pose_bone.bone.color):
        if color.palette == "CUSTOM":
            return tuple(color.custom.normal)
    return (1.0, 1.0, 1.0)


def _batch(
    shader: gpu.types.GPUShader,
    mesh: bpy.types.Mesh,
    share: np.ndarray,
    color: tuple[float, float, float],
) -> gpu.types.GPUBatch | None:
    """Return the triangles the share reaches, colored with the share as their opacity, or None when it reaches none."""
    count = len(mesh.vertices)
    positions = np.empty(count * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", positions)
    normals = np.empty(count * 3, dtype=np.float32)
    mesh.vertex_normals.foreach_get("vector", normals)
    positions = positions.reshape(-1, 3) + normals.reshape(-1, 3) * INFLUENCE_OFFSET
    triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    triangles = triangles.reshape(-1, 3)
    triangles = triangles[(share[triangles] > INFLUENCE_THRESHOLD).any(axis=1)]
    if not len(triangles):
        return None
    colors = np.empty((count, 4), dtype=np.float32)
    colors[:, :3] = color
    colors[:, 3] = share * INFLUENCE_ALPHA
    return batch_for_shader(
        shader, "TRIS", {"pos": positions, "color": colors}, indices=triangles
    )


def _draw() -> None:
    context = bpy.context
    skeleton = context.object
    if (
        skeleton is None
        or skeleton.type != "ARMATURE"
        or skeleton.mode != "POSE"
        or not rigging.influence_shown(skeleton)
    ):
        return
    found = _active_influence(skeleton)
    if found is None or not found[0]:
        return
    owners, color = found
    bone_names = {bone.name for bone in skeleton.data.bones}
    depsgraph = context.evaluated_depsgraph_get()
    shader = gpu.shader.from_builtin("SMOOTH_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    for mesh_object in rigging.get_skinned_meshes(skeleton):
        if not mesh_object.visible_get():
            continue
        columns, weights = _mesh_weights(mesh_object, bone_names)
        share = rigging.weight_share(weights, columns, owners)
        evaluated = mesh_object.evaluated_get(depsgraph)
        if len(evaluated.data.vertices) != len(share):
            continue
        batch = _batch(shader, evaluated.data, share, color)
        if batch is None:
            continue
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(evaluated.matrix_world)
            batch.draw(shader)
    gpu.state.blend_set("NONE")
    gpu.state.depth_test_set("NONE")
    gpu.state.depth_mask_set(True)


def forget_weights() -> None:
    """Drop the cached weights, so the next draw reads them again."""
    _weights.clear()


def register() -> None:
    global _handle
    _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")


def unregister() -> None:
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    forget_weights()
