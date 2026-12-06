"""Control shape presets, meshes built from code that the control rig places, turns and scales to fit the skin."""

import math
from collections.abc import Callable

import bmesh
import bpy
import numpy as np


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


def create_swivel_shape(name: str) -> bpy.types.Object:
    """Unit sphere drawn as two perpendicular circles, one around the bone and one along it."""
    segment_count = 16
    turns = [2 * math.pi * i / segment_count for i in range(segment_count)]
    around = [(math.cos(turn), 0.0, math.sin(turn)) for turn in turns]
    along = [(0.0, math.cos(turn), math.sin(turn)) for turn in turns]
    return _wire_shape(name, [(around, True), (along, True)])


def create_ball_shape(name: str) -> bpy.types.Object:
    """Smooth unit sphere with faces, which Blender draws solid in the bone's color."""
    mesh_builder = bmesh.new()
    bmesh.ops.create_uvsphere(
        mesh_builder, u_segments=24, v_segments=12, radius=1.0, calc_uvs=False
    )
    mesh = bpy.data.meshes.new(name)
    mesh_builder.to_mesh(mesh)
    mesh_builder.free()
    mesh.shade_smooth()
    return bpy.data.objects.new(name, mesh)


def create_line_shape(name: str) -> bpy.types.Object:
    """A line up Y from the origin to 1."""
    return _wire_shape(name, [([(0.0, 0.0, 0.0), (0.0, 1.0, 0.0)], False)])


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


def create_frame_shape(name: str) -> bpy.types.Object:
    """Unit square in the XZ plane."""
    return _wire_shape(name, [([(-1, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)], True)])


ARC_SHAPE_SWEEP: tuple[float, float] = (math.radians(20.0), math.radians(160.0))


def create_arc_shape(name: str) -> bpy.types.Object:
    """Band bent along a unit arc around the origin in XZ, over +Z from +X to -X, 2 wide along Y."""
    segment_count = 12
    low, high = ARC_SHAPE_SWEEP
    turns = [low + (high - low) * i / segment_count for i in range(segment_count + 1)]
    rail = [(math.cos(turn), math.sin(turn)) for turn in turns]
    points = [(x, -1.0, z) for x, z in rail] + [(x, 1.0, z) for x, z in rail[::-1]]
    return _wire_shape(name, [(points, True)])


HEADPHONE_SHAPE_SWEEP: tuple[float, float] = (0.0, math.pi)
HEADPHONE_CUP_RADIUS: float = 0.25  # against the arc's height


def create_headphone_shape(name: str) -> bpy.types.Object:
    """Two circles in YZ at X = -1 and 1, joined over +Z by an arc rising from their tops to 1."""
    segment_count = 16
    low, high = HEADPHONE_SHAPE_SWEEP
    turns = [low + (high - low) * i / segment_count for i in range(segment_count + 1)]
    radius = HEADPHONE_CUP_RADIUS
    arc = [
        (math.cos(turn), 0.0, radius + (1.0 - radius) * math.sin(turn))
        for turn in turns
    ]
    rim = [
        (
            radius * math.cos(2 * math.pi * i / segment_count),
            radius * math.sin(2 * math.pi * i / segment_count),
        )
        for i in range(segment_count)
    ]
    cups = [([(side, y, z) for y, z in rim], True) for side in (-1.0, 1.0)]
    return _wire_shape(name, [(arc, False), *cups])


def rounded_polygon(
    corners: list[tuple[float, float]], radius: float, steps: int = 4
) -> list[tuple[float, float]]:
    """Return the outline of a 2D polygon with each corner rounded to the radius."""
    outline = []
    count = len(corners)
    for index, corner in enumerate(corners):
        point = np.array(corner)
        before = np.array(corners[index - 1]) - point
        after = np.array(corners[(index + 1) % count]) - point
        before /= np.linalg.norm(before)
        after /= np.linalg.norm(after)
        half = math.acos(float(np.clip(before @ after, -1.0, 1.0))) / 2.0
        middle = point + (before + after) / np.linalg.norm(before + after) * (
            radius / math.sin(half)
        )
        start = point + before * radius / math.tan(half) - middle
        end = point + after * radius / math.tan(half) - middle
        sweep = math.atan2(start[0] * end[1] - start[1] * end[0], start @ end)
        turn = math.atan2(start[1], start[0])
        for step in range(steps + 1):
            angle = turn + sweep * step / steps
            outline.append(
                (
                    float(middle[0] + radius * math.cos(angle)),
                    float(middle[1] + radius * math.sin(angle)),
                )
            )
    return outline


LOLLIPOP_SHAPE_RADIUS: float = 0.25  # against the stick's length


def create_lollipop_shape(name: str) -> bpy.types.Object:
    """A stick up Y from the origin to 1, with a circle in YZ on its tip."""
    segment_count = 16
    radius = LOLLIPOP_SHAPE_RADIUS
    circle = [
        (
            0.0,
            1.0 + radius - radius * math.cos(2 * math.pi * i / segment_count),
            radius * math.sin(2 * math.pi * i / segment_count),
        )
        for i in range(segment_count)
    ]
    return _wire_shape(
        name, [([(0.0, 0.0, 0.0), (0.0, 1.0, 0.0)], False), (circle, True)]
    )


CHEST_SHAPE_SWEEP: float = math.radians(45.0)  # half the angle each plate wraps


def densify(
    points: list[tuple[float, float]], step: float
) -> list[tuple[float, float]]:
    """Return a closed 2D outline with points added so no segment is longer than the step."""
    dense = []
    for index, start in enumerate(points):
        end = points[(index + 1) % len(points)]
        count = max(1, math.ceil(math.dist(start, end) / step))
        dense.extend(
            (
                start[0] + (end[0] - start[0]) * i / count,
                start[1] + (end[1] - start[1]) * i / count,
            )
            for i in range(count)
        )
    return dense


def create_chest_shape(name: str) -> bpy.types.Object:
    """Two triangles with rounded corners pointing down -Z, -1 to 1 on Z, bent around the unit circle in XY to face +Y and -Y."""
    triangle = densify(
        rounded_polygon([(-1.0, 1.0), (0.0, -1.0), (1.0, 1.0)], 0.25), 0.1
    )
    plates = [
        (
            [
                (
                    math.sin(CHEST_SHAPE_SWEEP * x),
                    side * math.cos(CHEST_SHAPE_SWEEP * x),
                    z,
                )
                for x, z in triangle
            ],
            True,
        )
        for side in (-1.0, 1.0)
    ]
    return _wire_shape(name, plates)


MASTER_SHAPE_CORNER: float = 0.5  # where each bracket bends around, on X and Z
MASTER_SHAPE_RADII: tuple[float, float] = (
    0.355,
    0.51,
)  # inner and outer radius of each bracket
MASTER_SHAPE_SWEEP: float = math.radians(
    29.0
)  # half the angle each bracket bends through


def bent_bar(
    center: tuple[float, float],
    radii: tuple[float, float],
    turns: tuple[float, float],
    steps: int = 8,
) -> list[tuple[float, float]]:
    """Return the outline of a bar bent around a 2D center between two radii and two angles, its ends rounded."""
    inner, outer = radii
    middle, half = (inner + outer) / 2.0, (outer - inner) / 2.0
    start, end = turns

    def at(
        radius: float, turn: float, origin: tuple[float, float] = center
    ) -> tuple[float, float]:
        return (
            origin[0] + radius * math.cos(turn),
            origin[1] + radius * math.sin(turn),
        )

    arc = [start + (end - start) * i / steps for i in range(steps + 1)]
    outline = [at(outer, turn) for turn in arc]
    tip = at(middle, end)
    outline += [at(half, end + math.pi * i / steps, tip) for i in range(1, steps)]
    outline += [at(inner, turn) for turn in reversed(arc)]
    tip = at(middle, start)
    outline += [
        at(half, start + math.pi + math.pi * i / steps, tip) for i in range(1, steps)
    ]
    return outline


def create_master_shape(name: str) -> bpy.types.Object:
    """Four brackets bent around the corners of a square in XZ, about 2 across."""
    corner = MASTER_SHAPE_CORNER
    strokes = []
    for x_sign, z_sign in ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)):
        turn = math.atan2(z_sign, x_sign)
        outline = bent_bar(
            (x_sign * corner, z_sign * corner),
            MASTER_SHAPE_RADII,
            (turn - MASTER_SHAPE_SWEEP, turn + MASTER_SHAPE_SWEEP),
        )
        strokes.append(([(x, 0.0, z) for x, z in outline], True))
    return _wire_shape(name, strokes)


SADDLE_SHAPE_DIPS: tuple[float, float] = (
    0.354,
    0.086,
)  # along Y, the cosines of twice and four times the turn


def create_saddle_shape(name: str) -> bpy.types.Object:
    """Unit ring around Y that dips down Y toward +Z and -Z and rises toward +X and -X."""
    segment_count = 64
    twice, four_times = SADDLE_SHAPE_DIPS
    points = []
    for i in range(segment_count):
        turn = 2.0 * math.pi * i / segment_count
        points.append(
            (
                math.sin(turn),
                -twice * math.cos(2.0 * turn) - four_times * math.cos(4.0 * turn),
                math.cos(turn),
            )
        )
    return _wire_shape(name, [(points, True)])


PRESETS: dict[str, tuple[str, Callable[[str], bpy.types.Object]]] = {
    "circle": ("Circle", create_circle_shape),
    "box": ("Box", create_box_shape),
    "diamond": ("Diamond", create_diamond_shape),
    "sphere": ("Sphere", create_sphere_shape),
    "swivel": ("Swivel", create_swivel_shape),
    "square": ("Square", create_square_shape),
    "frame": ("Frame", create_frame_shape),
    "master": ("Master", create_master_shape),
    "pelvis_hips": ("Pelvis", create_saddle_shape),
    "hitbox": ("Hitbox", create_box_shape),
    "arc": ("Arc", create_arc_shape),
    "headphone": ("Headphone", create_headphone_shape),
    "chest": ("Chest", create_chest_shape),
    "ball": ("Ball", create_ball_shape),
    "lollipop": ("Lollipop", create_lollipop_shape),
    "line": ("Line", create_line_shape),
}


def create_control_shapes(prefix: str) -> dict[str, bpy.types.Object]:
    """Return every preset's shape for a rig, created under the prefix when missing, keyed by its role."""
    return {
        key: get_or_create_shape(f"{prefix}_{label}_Shape", create)
        for key, (label, create) in PRESETS.items()
    }
