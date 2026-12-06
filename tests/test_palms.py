"""Offline tests for how the control rig finds the palm bones it drives."""

import unittest

from yello_ext import rigging


class TestPalms(unittest.TestCase):
    """rigging._palms: the palm rigorous gives each digit, with its first joint and first control."""

    def test_only_digits_rigorous_gives_a_palm_have_one(self):
        systems = [
            {
                "type": "finger",
                "name": "index",
                "side": "L",
                "chain": ["Arm_Hand_Finger1_Joint1_L", "Arm_Hand_Finger1_Joint2_L"],
                "interpolation": [
                    {
                        "bone": "Arm_Hand_Finger1_Palm_L",
                        "type": "palm",
                        "owner": "Arm_Hand_Finger1_Joint1_L",
                        "follows": "Arm_Hand_Finger1_Joint1_L",
                        "swing": 0.0,
                        "twist": 0.0,
                    }
                ],
            },
            {"type": "arm", "side": "L", "hand": "Arm_Hand_L"},
        ]
        self.assertEqual(
            rigging._palms(systems),
            [
                (
                    "Arm_Hand_Finger1_Palm_L",
                    "Arm_Hand_Finger1_Joint1_L",
                    "Arm_Hand_Finger1_Joint1_Control_L",
                )
            ],
        )


if __name__ == "__main__":
    unittest.main()
