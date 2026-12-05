"""Offline tests for the bone lengths rigorous stores in each glTF node's extras."""

import math
import unittest

import numpy as np
from yello_ext import rigging


class _Vector:
    """Enough of mathutils.Vector for fit_bone_lengths."""

    def __init__(self, values):
        self.values = np.array(values, dtype=float)

    def __sub__(self, other):
        return _Vector(self.values - other.values)

    @property
    def length(self):
        return float(np.linalg.norm(self.values))

    def angle(self, other):
        cosine = self.values @ other.values / (self.length * other.length)
        return math.acos(max(-1.0, min(1.0, cosine)))

    def copy(self):
        return _Vector(self.values)


class _EditBone:
    """An edit bone whose length moves its tail along its direction, as Blender's does."""

    def __init__(self, name, head, tail, parent=None, **properties):
        self.name = name
        self.head = _Vector(head)
        self.tail = _Vector(tail)
        self.parent = parent
        self.children = []
        self.properties = properties
        if parent is not None:
            parent.children.append(self)

    def get(self, key, default=None):
        return self.properties.get(key, default)

    @property
    def length(self):
        return (self.tail - self.head).length

    @length.setter
    def length(self, value):
        direction = (self.tail - self.head).values
        self.tail = _Vector(
            self.head.values + direction / np.linalg.norm(direction) * value
        )


class _EditBones(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            return next(bone for bone in self if bone.name == key)
        return super().__getitem__(key)


def _arm(**lengths):
    """Return an upper arm pointing at its forearm, a forearm and a leaf hand far longer than it."""
    upper = _EditBone("Arm_Upper_L", (0, 0, 1), (0.1, 0, 1), **lengths.get("upper", {}))
    lower = _EditBone("Arm_Lower_L", (0.3, 0, 1), (0.4, 0, 1), upper)
    hand = _EditBone(
        "Arm_Hand_L", (0.4, 0, 1), (0.4, 0, 0.5), lower, **lengths.get("hand", {})
    )
    return _EditBones([upper, lower, hand])


class TestStoredLengths(unittest.TestCase):
    def test_sets_the_length_keeping_head_and_direction(self):
        bone = _EditBone("Tail_Joint1", (0, 0, 1), (0, 0.3, 1.4), length=0.2)
        self.assertEqual(rigging.apply_stored_lengths([bone]), {"Tail_Joint1"})
        np.testing.assert_allclose(bone.head.values, (0, 0, 1))
        np.testing.assert_allclose(bone.tail.values, (0, 0.12, 1.16))

    def test_takes_the_armatures_world_scale_out(self):
        bone = _EditBone("Head_Joint1", (0, 0, 0), (0, 0, 1), length=0.5)
        rigging.apply_stored_lengths([bone], scale=0.01)
        self.assertAlmostEqual(bone.length, 50.0)

    def test_ignores_a_length_that_is_not_a_positive_number(self):
        bones = [
            _EditBone(f"Bone{number}", (0, 0, 0), (0, 0, 1), length=value)
            for number, value in enumerate((0.0, -1.0, "0.5", True))
        ]
        self.assertEqual(rigging.apply_stored_lengths(bones), set())
        for bone in bones:
            self.assertAlmostEqual(bone.length, 1.0)

    def test_a_stored_length_wins_over_the_heuristics(self):
        bones = _arm(upper={"length": 0.25}, hand={"length": 0.4})
        rigging.fit_bone_lengths(bones)
        self.assertAlmostEqual(bones["Arm_Upper_L"].length, 0.25)
        self.assertAlmostEqual(bones["Arm_Hand_L"].length, 0.4)
        np.testing.assert_allclose(bones["Arm_Hand_L"].tail.values, (0.4, 0, 0.6))

    def test_a_skeleton_without_lengths_keeps_the_heuristics(self):
        bones = _arm()
        self.assertEqual(rigging.fit_bone_lengths(bones), 2)
        np.testing.assert_allclose(bones["Arm_Upper_L"].tail.values, (0.3, 0, 1))
        self.assertAlmostEqual(bones["Arm_Hand_L"].length, 0.05)


if __name__ == "__main__":
    unittest.main()
