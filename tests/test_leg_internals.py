"""Offline tests for the names of the internal bones that stretch a leg, hang its foot and carry its pole."""

import unittest

from yello_ext import rigging


class TestLegInternalNames(unittest.TestCase):
    """rigging.leg_internal_name: no suffix, never a control and never taken for a deform helper."""

    names = [
        rigging.leg_internal_name(part, side)
        for part in rigging.LegInternal
        for side in ("L", "R")
    ] + [
        name
        for side in ("L", "R")
        for name in (rigging.ankle_name(side), rigging.pole_space_name(side))
    ]

    def test_they_name_no_category(self):
        for name in self.names:
            self.assertNotIn("Driver", name)
            self.assertFalse(rigging.shown_with_controls(name))

    def test_they_are_all_different(self):
        self.assertEqual(len(set(self.names)), len(self.names))


class TestOffsetNames(unittest.TestCase):
    """rigging.offset_name: the bone holding a deform bone's frame under its control keeps the side last."""

    def test_the_side_stays_last(self):
        self.assertEqual(rigging.offset_name("Arm_Upper_L"), "Arm_Upper_Offset_L")
        self.assertEqual(rigging.offset_name("Head"), "Head_Offset")


if __name__ == "__main__":
    unittest.main()
