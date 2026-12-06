"""Offline tests for fitting control shapes to a character's skin."""

import math
import unittest

import numpy as np
from yello_ext import control_shapes, rigging


def _skin(positions, faces, weights, columns):
    """Build a Skin from faces, numbering edges as the faces first use them."""
    edge_index = {}
    corner_edges, corner_faces = [], []
    for face_number, face in enumerate(faces):
        for start, end in zip(face, face[1:] + face[:1]):
            key = (min(start, end), max(start, end))
            corner_edges.append(edge_index.setdefault(key, len(edge_index)))
            corner_faces.append(face_number)
    return rigging.Skin(
        np.array(positions, dtype=float),
        np.array(sorted(edge_index, key=edge_index.get), dtype=np.int64),
        np.array(corner_edges, dtype=np.int64),
        np.array(corner_faces, dtype=np.int64),
        np.array(weights, dtype=float),
        columns,
    )


def _tube(center_x, radius, column, columns=2, segments=12, seams=()):
    """Return the positions, faces and weights of an open tube along Z, split at the given segments."""
    positions, weights, rings = [], [], []
    for height in (0.0, 1.0):
        ring = []
        for k in range(segments):
            angle = 2.0 * math.pi * k / segments
            ring.append(len(positions))
            positions.append(
                (center_x + radius * math.cos(angle), radius * math.sin(angle), height)
            )
            weights.append([1.0 if c == column else 0.0 for c in range(columns)])
        for k in seams:
            ring.append(len(positions))
            positions.append(positions[ring[k]])
            weights.append(weights[ring[k]])
        rings.append(ring)
    faces = []
    for k in range(segments):
        following = (k + 1) % segments
        if following in seams:
            following = segments + seams.index(following)
        faces.append(
            [rings[0][k], rings[0][following], rings[1][following], rings[1][k]]
        )
    return positions, faces, weights


class TestFitEllipse(unittest.TestCase):
    def test_recovers_a_turned_ellipse(self):
        turns = np.linspace(0.0, 2.0 * math.pi, 240, endpoint=False)
        angle = math.radians(30.0)
        local = np.stack((3.0 * np.cos(turns), 1.0 * np.sin(turns)), axis=1)
        rotation = np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        )
        points = local @ rotation.T + np.array((2.0, -1.0))
        center, found_angle, radii = rigging.fit_ellipse(points)
        np.testing.assert_allclose(center, (2.0, -1.0), atol=0.05)
        np.testing.assert_allclose(radii, (3.0, 1.0), rtol=0.05)
        self.assertAlmostEqual(math.degrees(found_angle) % 180.0, 30.0, delta=3.0)

    def test_stays_square_to_its_axes_when_it_may_not_turn(self):
        points = np.array([(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)])
        _, angle, _ = rigging.fit_ellipse(
            points @ np.array([[2.0, 1.0], [-1.0, 2.0]]), turn=False
        )
        self.assertEqual(angle, 0.0)


class TestSliceSkin(unittest.TestCase):
    def test_keeps_the_outline_around_the_bone(self):
        arm = _tube(0.0, 1.0, column=0)
        body = _tube(3.0, 1.5, column=1)
        offset = len(arm[0])
        skin = _skin(
            arm[0] + body[0],
            arm[1] + [[i + offset for i in face] for face in body[1]],
            arm[2] + body[2],
            {"Arm": 0, "Body": 1},
        )
        ownership = rigging.skin_ownership(skin, frozenset({"Arm"}))
        points, outline = rigging.slice_skin(
            skin, ownership, np.array((0.0, 0.0, 0.5)), np.array((0.0, 0.0, 1.0))
        )
        self.assertEqual(len(points), 12)
        self.assertEqual(len(outline), 12)
        np.testing.assert_allclose(np.linalg.norm(points[:, :2], axis=1), 1.0)

    def test_follows_the_outline_across_split_seams(self):
        positions, faces, weights = _tube(0.0, 1.0, column=0, columns=1, seams=(0, 6))
        split = _skin(positions, faces, weights, {"Arm": 0})
        welded = rigging._weld_skin(split)
        origin, normal = np.array((0.0, 0.0, 0.5)), np.array((0.0, 0.0, 1.0))
        ownership = rigging.skin_ownership(welded, frozenset({"Arm"}))
        points, _ = rigging.slice_skin(welded, ownership, origin, normal)
        self.assertEqual(len(points), 12)
        ownership = rigging.skin_ownership(split, frozenset({"Arm"}))
        points, _ = rigging.slice_skin(split, ownership, origin, normal)
        self.assertLess(len(points), 12)


class TestSkinOwnership(unittest.TestCase):
    def test_is_the_owners_share_of_each_vertex(self):
        skin = rigging.Skin(
            np.zeros((3, 3)),
            np.zeros((0, 2), dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.array([[0.75, 0.25], [0.0, 2.0], [0.0, 0.0]]),
            {"Upper": 0, "Lower": 1},
        )
        np.testing.assert_allclose(
            rigging.skin_ownership(skin, frozenset({"Upper"})), (0.75, 0.0, 0.0)
        )


class TestFitArc(unittest.TestCase):
    def test_clears_the_cap_over_the_joint(self):
        turns = np.radians(np.linspace(0.0, 180.0, 400))
        cap = np.stack((2.0 * np.cos(turns), np.sin(turns)), axis=1)
        inside = cap * np.linspace(0.2, 0.9, len(cap))[:, None]
        reach = rigging.arc_reach(np.concatenate((cap, inside)))
        radii = np.array(rigging.fit_arc(reach))
        np.testing.assert_array_less((1.95, 0.95), radii)
        np.testing.assert_array_less(radii, (2.3, 1.15))

    def test_spans_the_head_ear_to_ear(self):
        turns = np.radians(np.linspace(0.0, 180.0, 400))
        head = np.stack((np.cos(turns), 1.5 * np.sin(turns)), axis=1)
        sweep = rigging.HEADPHONE_SHAPE_SWEEP
        radii = np.array(rigging.fit_arc(rigging.arc_reach(head, sweep), sweep))
        np.testing.assert_array_less((0.95, 1.45), radii)
        np.testing.assert_array_less(radii, (1.15, 1.7))

    def test_gives_up_when_the_skin_lies_one_way(self):
        reach = rigging.arc_reach(np.array([(0.0, 1.0), (0.0, 2.0)]))
        self.assertIsNone(rigging.fit_arc(reach))


class TestRoundedPolygon(unittest.TestCase):
    def test_rounds_each_corner_inside_the_polygon(self):
        outline = np.array(
            control_shapes.rounded_polygon([(-1.0, 1.0), (0.0, -1.0), (1.0, 1.0)], 0.25)
        )
        self.assertGreater(outline[:, 1].min(), -1.0)
        self.assertLess(np.abs(outline[:, 0]).max(), 1.0)
        self.assertAlmostEqual(outline[:, 1].max(), 1.0)


class TestClearPlates(unittest.TestCase):
    def test_clears_a_flat_back_at_the_plates_edges(self):
        sides = np.linspace(-0.7, 0.7, 15)
        depths = np.concatenate((np.full(15, 1.0), np.full(15, -1.0)))
        middle, half = rigging.clear_plates(
            np.concatenate((sides, sides)), depths, 1.0, 0.1
        )
        bend = math.sqrt(1.0 - 0.7**2)
        self.assertAlmostEqual(middle, 0.0, delta=0.05)
        self.assertGreaterEqual(middle + half * bend, 1.1 - 1e-6)
        self.assertLessEqual(middle - half * bend, -1.1 + 1e-6)


class TestControlInfluenceBones(unittest.TestCase):
    SYSTEMS = [
        {
            "type": "spine",
            "pelvis": "Hips",
            "vertebrae": ["Spine1", "Spine2", "Spine3"],
        },
        {
            "type": "leg",
            "side": "L",
            "upper_leg": "UpLeg",
            "lower_leg": "Leg",
            "foot": "Foot",
            "toe": "Toe",
        },
        {
            "type": "arm",
            "side": "L",
            "shoulder": "Shoulder",
            "upper_arm": "Arm",
            "forearm": "ForeArm",
            "hand": "Hand",
        },
    ]

    def test_follows_the_bone_a_control_drives(self):
        self.assertEqual(
            rigging.control_influence_bones(self.SYSTEMS, "Arm_Upper_Control_L"),
            {"Arm"},
        )

    def test_reaches_the_whole_part_a_leg_control_moves(self):
        influence = rigging.control_influence_bones
        self.assertEqual(influence(self.SYSTEMS, "Leg_Foot_Control_L"), {"Foot", "Toe"})
        self.assertEqual(
            influence(self.SYSTEMS, "Leg_Pole_Control_L"), {"UpLeg", "Leg"}
        )
        self.assertEqual(
            influence(self.SYSTEMS, "Spine_Chest_Control"), {"Spine2", "Spine3"}
        )

    def test_is_empty_for_a_control_that_drives_nothing(self):
        self.assertEqual(
            rigging.control_influence_bones(self.SYSTEMS, "Root_Control"), set()
        )


def _fit(owner, origin, **options):
    """Return a ring fit across Z through the origin, its owner the one bone given."""
    return rigging.ControlFit(
        (np.array(origin, dtype=float),),
        np.array((0.0, 0.0, 1.0)),
        np.array((1.0, 0.0, 0.0)),
        frozenset({owner}),
        **options,
    )


class TestMidlineControls(unittest.TestCase):
    """A midline control mirrors onto itself and stays square to the character, whatever the skin does."""

    def _slanted_skin(self):
        positions, faces, weights = _tube(0.0, 1.0, column=0, columns=1, segments=24)
        angle = math.radians(25.0)
        turn = np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        )
        stretched = np.array(positions)
        stretched[:, :2] = (stretched[:, :2] * (1.6, 1.0)) @ turn.T + (0.3, 0.0)
        return _skin(stretched.tolist(), faces, weights, {"Chest": 0})

    def test_the_skin_alone_would_slant_and_shift_the_shape(self):
        outline = rigging.fit_outline(
            self._slanted_skin(), _fit("Chest", (0.0, 0.0, 0.5)), 0.0
        )
        self.assertGreater(outline.center[0], 0.1)
        self.assertGreater(abs(outline.first[0] * outline.first[1]), 0.05)

    def test_a_symmetric_fit_centers_on_the_midline_and_squares_its_axes(self):
        outline = rigging.fit_outline(
            self._slanted_skin(), _fit("Chest", (0.0, 0.0, 0.5), symmetric=True), 0.0
        )
        self.assertAlmostEqual(outline.center[0], 0.0, places=9)
        for axis in (outline.first, outline.second):
            self.assertAlmostEqual(axis[0] * axis[1], 0.0, places=9)

    def test_a_midline_controls_frame_lies_on_x_zero_with_its_x_to_the_left(self):
        head, tail, z_axis = rigging.midline_axes((0.0148, 0.0, 1.0), (0.03, 0.05, 1.3))
        self.assertEqual((head[0], tail[0], z_axis[0]), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(float(z_axis @ (tail - head)), 0.0)
        x_axis = np.cross(tail - head, z_axis)
        self.assertGreater(x_axis[0], 0.0)

    def test_a_midline_control_keeps_the_side_its_x_axis_leans(self):
        _, _, z_axis = rigging.midline_axes(
            (0.002, 0.0, 1.0), (0.0, 0.01, 0.9), (0.0, -1.0, 0.0)
        )
        self.assertEqual(z_axis[0], 0.0)
        self.assertLess(z_axis[1], 0.0)

    def test_a_bone_across_the_midline_has_no_midline_frame(self):
        self.assertIsNone(rigging.midline_axes((-0.1, 0.0, 1.0), (0.1, 0.0, 1.0)))


class TestDigitCells(unittest.TestCase):
    """A digit's ring spans its share of the cross-section, by rigging.fit_cell."""

    def _mitten(self):
        """Return a flat tube 2 wide and 0.8 thick along Z, two digits fused inside it."""
        positions, faces, weights = _tube(0.0, 1.0, column=0, columns=1, segments=48)
        flattened = [(x, 0.4 * y, z) for x, y, z in positions]
        return _skin(flattened, faces, weights, {"Finger1": 0})

    def test_a_mitten_splits_between_its_digits(self):
        outline = rigging.fit_outline(
            self._mitten(),
            _fit(
                "Finger1",
                (-0.5, 0.0, 0.5),
                rivals=(((0.5, 0.0, 0.0), (0.5, 0.0, 1.0)),),
            ),
            1.0,
        )
        turns = np.linspace(0.0, 2.0 * math.pi, 360)[:, None]
        ring = (
            outline.center
            + outline.first * outline.radii[0] * np.cos(turns)
            + outline.second * outline.radii[1] * np.sin(turns)
        )
        self.assertAlmostEqual(ring[:, 0].max(), 0.0, delta=0.1)
        self.assertAlmostEqual(ring[:, 0].min(), -1.0, delta=0.1)
        self.assertAlmostEqual(ring[:, 1].max(), 0.4, delta=0.1)

    def test_a_digit_alone_spans_its_whole_cross_section(self):
        outline = rigging.fit_outline(
            self._mitten(),
            _fit(
                "Finger1", (0.0, 0.0, 0.5), rivals=(((9.0, 0.0, 0.0), (9.0, 0.0, 1.0)),)
            ),
            1.0,
        )
        np.testing.assert_allclose(
            sorted(outline.radii),
            np.array((0.4, 1.0)) * rigging.CONTROL_FIT_STANDOFF,
            atol=0.01,
        )


class TestOwnedBones(unittest.TestCase):
    """The skin a control is fitted to stops at other systems' bones, by rigging.owned_bones."""

    PARENTS = {
        "Spine_Joint3": None,
        "Strap": "Spine_Joint3",
        "Arm_Clavicle_L": "Spine_Joint3",
        "Arm_Upper_L": "Arm_Clavicle_L",
        "Arm_Upper_Twist1_L": "Spine_Joint3",
        "Arm_Hand_L": "Arm_Upper_L",
        "Arm_Hand_Finger1_Palm_L": "Arm_Hand_L",
        "Head_Joint1": "Spine_Joint3",
        "Misc_Sunglasses": "Head_Joint1",
    }
    CLAIMED = {
        "Spine_Joint3",
        "Arm_Clavicle_L",
        "Arm_Upper_L",
        "Arm_Hand_L",
        "Head_Joint1",
    }
    INTERPOLATION = {
        "Arm_Upper_Twist1_L": {"type": "twist", "owner": "Arm_Upper_L"},
        "Arm_Hand_Finger1_Palm_L": {"type": "palm", "owner": "Arm_Hand_Finger1_L"},
    }

    def test_a_chest_keeps_only_the_loose_bones_it_carries(self):
        self.assertEqual(
            rigging.owned_bones(
                "Spine_Joint3", self.PARENTS, self.CLAIMED, self.INTERPOLATION
            ),
            {"Spine_Joint3", "Strap"},
        )

    def test_a_twist_or_palm_bone_goes_with_the_limb_it_follows(self):
        self.assertIn(
            "Arm_Upper_Twist1_L",
            rigging.owned_bones(
                "Arm_Upper_L", self.PARENTS, self.CLAIMED, self.INTERPOLATION
            ),
        )
        self.assertIn(
            "Arm_Hand_Finger1_Palm_L",
            rigging.owned_bones(
                "Arm_Hand_L", self.PARENTS, self.CLAIMED, self.INTERPOLATION
            ),
        )


class TestSwivel(unittest.TestCase):
    """An accessory's swivel is a sphere across the skin it carries, by rigging.fit_swivel."""

    def test_centers_on_the_skin_and_reaches_halfway_through_it(self):
        positions, faces, weights = _tube(0.0, 0.5, column=0, columns=1)
        skin = _skin(positions, faces, weights, {"Pocket": 0})
        center, radius = rigging.fit_swivel(skin, _fit("Pocket", (9.0, 9.0, 9.0)), 0.0)
        np.testing.assert_allclose(center, (0.0, 0.0, 0.5), atol=1e-9)
        self.assertAlmostEqual(
            radius, math.hypot(0.5, 0.5) * rigging.CONTROL_FIT_STANDOFF
        )

    def test_is_none_without_skin(self):
        positions, faces, weights = _tube(0.0, 0.5, column=0, columns=1)
        skin = _skin(positions, faces, weights, {"Pocket": 0})
        self.assertIsNone(rigging.fit_swivel(skin, _fit("Belt", (0.0, 0.0, 0.0)), 0.0))
