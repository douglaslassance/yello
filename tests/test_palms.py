"""Offline tests for how the control rig finds the palm bones it drives."""

import unittest

from yello_ext import rigging


class TestPalmName(unittest.TestCase):
    """rigging.palm_name: the rigorous spec's palm for a digit's first joint."""

    def test_a_fingers_first_joint_gives_its_palm(self):
        self.assertEqual(
            rigging.palm_name("Arm_Hand_Finger1_Joint1_L"), "Arm_Hand_Finger1_Palm_L"
        )

    def test_a_one_bone_finger_takes_its_palm_before_the_side(self):
        self.assertEqual(
            rigging.palm_name("Arm_Hand_Finger2_R"), "Arm_Hand_Finger2_Palm_R"
        )


class TestPalms(unittest.TestCase):
    """rigging._palms: each digit's palm, first joint and first control."""

    def test_only_digits_have_palms(self):
        systems = [
            {
                "type": "finger",
                "name": "index",
                "side": "L",
                "chain": ["Arm_Hand_Finger1_Joint1_L", "Arm_Hand_Finger1_Joint2_L"],
            },
            {"type": "arm", "side": "L", "hand": "Arm_Hand_L"},
        ]
        self.assertEqual(
            rigging._palms(systems),
            [
                (
                    "Arm_Hand_Finger1_Palm_L",
                    "Arm_Hand_Finger1_Joint1_L",
                    "Arm_Hand_Finger1_Joint1_Ctrl_L",
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
