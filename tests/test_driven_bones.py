"""Offline tests for how the control rig reads the interpolation bones, chains and Misc parts rigorous classifies."""

import math
import unittest
from types import SimpleNamespace

from yello_ext import rigging


def _entry(bone, kind, owner, follows, swing=0.0, twist=0.0):
    return {
        "bone": bone,
        "type": kind,
        "owner": owner,
        "follows": follows,
        "swing": swing,
        "twist": twist,
    }


SYSTEMS = [
    {
        "type": "arm",
        "side": "L",
        "upper_arm": "Arm_Upper_L",
        "forearm": "Arm_Lower_L",
        "hand": "Arm_Hand_L",
        "interpolation": [
            _entry(
                "Arm_Upper_Twist1_L", "twist", "Arm_Upper_L", "Arm_Upper_L", 0, -0.5
            ),
            _entry("Arm_Lower_Twist1_L", "twist", "Arm_Lower_L", "Arm_Hand_L", 0, 0.5),
            _entry(
                "Arm_Lower_Blend_L", "blend", "Arm_Lower_L", "Arm_Lower_L", 0.5, 0.5
            ),
            _entry("Arm_Hand_Blend_L", "blend", "Arm_Hand_L", "Arm_Hand_L", 0.5, 0.75),
        ],
    },
    {
        "type": "finger",
        "name": "index",
        "side": "L",
        "chain": ["Arm_Hand_Finger1_Joint1_L", "Arm_Hand_Finger1_Joint2_L"],
        "interpolation": [
            _entry(
                "Arm_Hand_Finger1_Palm_L",
                "palm",
                "Arm_Hand_Finger1_Joint1_L",
                "Arm_Hand_Finger1_Joint1_L",
            )
        ],
    },
    {
        "type": "chain",
        "name": "Scarf",
        "side": None,
        "parent": "Head",
        "chain": ["Scarf_Joint1", "Scarf_Joint2"],
    },
    {
        "type": "misc",
        "parts": [
            {"bone": "Misc_Sunglasses", "side": None, "parent": "Head"},
            {"bone": "Misc_Pocket_L", "side": "L", "parent": "Arm_Upper_Twist1_L"},
        ],
    },
]

PARENTS = {
    "Head": None,
    "Arm_Upper_L": None,
    "Arm_Upper_Twist1_L": "Arm_Upper_L",
    "Arm_Lower_L": "Arm_Upper_L",
    "Arm_Lower_Twist1_L": "Arm_Lower_L",
    "Arm_Lower_Twist1_End_L": "Arm_Lower_Twist1_L",
    "Arm_Lower_Blend_L": "Arm_Upper_L",
    "Arm_Hand_L": "Arm_Lower_L",
    "Arm_Hand_Blend_L": "Arm_Lower_L",
    "Arm_Hand_Finger1_Palm_L": "Arm_Hand_L",
    "Arm_Hand_Finger1_Joint1_L": "Arm_Hand_L",
    "Arm_Hand_Finger1_Joint2_L": "Arm_Hand_Finger1_Joint1_L",
    "Scarf_Joint1": "Head",
    "Scarf_Joint2": "Scarf_Joint1",
    "Misc_Sunglasses": "Head",
    "Misc_Pocket_L": "Arm_Upper_Twist1_L",
}


def _bones(parents):
    """Stand-ins for Blender bones with their parent and children."""
    bones = {
        name: SimpleNamespace(name=name, children=[], collections=[])
        for name in parents
    }
    for name, parent in parents.items():
        bones[name].parent = bones.get(parent)
        if parent:
            bones[parent].children.append(bones[name])
    return list(bones.values())


class TestInterpolationBones(unittest.TestCase):
    """rigging.interpolation_bones: the twist, blend and palm bones the systems list."""

    def test_lists_every_entry_by_its_bone(self):
        self.assertEqual(
            set(rigging.interpolation_bones(SYSTEMS)),
            {
                "Arm_Upper_Twist1_L",
                "Arm_Lower_Twist1_L",
                "Arm_Lower_Blend_L",
                "Arm_Hand_Blend_L",
                "Arm_Hand_Finger1_Palm_L",
            },
        )

    def test_only_a_hand_or_foot_blend_is_its_limbs_end(self):
        found = rigging.interpolation_bones(SYSTEMS)
        self.assertTrue(found["Arm_Hand_Blend_L"]["end"])
        self.assertFalse(found["Arm_Lower_Blend_L"]["end"])
        self.assertFalse(found["Arm_Upper_Twist1_L"]["end"])

    def test_a_rig_without_them_has_none(self):
        mixamo = [
            {
                "type": "arm",
                "side": "L",
                "upper_arm": "LeftArm",
                "forearm": "LeftForeArm",
                "hand": "LeftHand",
            }
        ]
        self.assertEqual(rigging.interpolation_bones(mixamo), {})
        self.assertEqual(
            rigging.unmapped_bones(_bones({"LeftArm": None}), mixamo), set()
        )


class TestUnmappedBones(unittest.TestCase):
    """rigging.unmapped_bones: the bones retargeting never maps."""

    def test_holds_interpolation_and_misc_bones_and_an_end_joint_under_them(self):
        self.assertEqual(
            rigging.unmapped_bones(_bones(PARENTS), SYSTEMS),
            {
                "Arm_Upper_Twist1_L",
                "Arm_Lower_Twist1_L",
                "Arm_Lower_Twist1_End_L",
                "Arm_Lower_Blend_L",
                "Arm_Hand_Blend_L",
                "Arm_Hand_Finger1_Palm_L",
                "Misc_Sunglasses",
                "Misc_Pocket_L",
            },
        )


class TestMisc(unittest.TestCase):
    """rigging.misc_bones and rigging.buildable: each Misc part built as a chain of one joint."""

    def test_lists_its_parts(self):
        self.assertEqual(
            rigging.misc_bones(SYSTEMS), {"Misc_Sunglasses", "Misc_Pocket_L"}
        )

    def test_each_part_becomes_a_chain_of_one_joint(self):
        built = rigging.buildable(SYSTEMS)
        self.assertNotIn("misc", [system["type"] for system in built])
        self.assertIn(
            {
                "type": "chain",
                "side": "L",
                "parent": "Arm_Upper_Twist1_L",
                "chain": ["Misc_Pocket_L"],
            },
            built,
        )
        self.assertEqual(rigging.buildable(built), built)

    def test_its_parts_are_bones_the_rig_drives(self):
        self.assertLessEqual(
            {"Misc_Sunglasses", "Misc_Pocket_L"}, rigging.extract_bone_names(SYSTEMS)
        )

    def test_each_control_moves_its_own_bone(self):
        self.assertEqual(
            rigging.control_influence_bones(
                rigging.buildable(SYSTEMS), "Misc_Pocket_Control_L"
            ),
            {"Misc_Pocket_L"},
        )


class TestChains(unittest.TestCase):
    """How a chain or Misc part moves and is named."""

    def test_a_part_under_a_twist_bone_moves_with_its_limb(self):
        interpolation = rigging.interpolation_bones(SYSTEMS)
        self.assertEqual(
            rigging.followed_limb("Arm_Upper_Twist1_L", PARENTS, interpolation),
            "Arm_Upper_L",
        )
        self.assertEqual(rigging.followed_limb("Head", PARENTS, interpolation), "Head")

    def test_names_each_control_before_its_side(self):
        self.assertEqual(
            rigging.chain_control_name("Misc_Pocket_L"), "Misc_Pocket_Control_L"
        )
        self.assertEqual(
            rigging.chain_control_name("Scarf_Joint2"), "Scarf_Joint2_Control"
        )

    def test_each_control_moves_its_own_joint(self):
        self.assertEqual(
            rigging.control_influence_bones(SYSTEMS, "Scarf_Joint2_Control"),
            {"Scarf_Joint2"},
        )

    def test_hidden_blend_bones_keep_the_side_last(self):
        self.assertEqual(
            rigging.blend_internal_names("Leg_Foot_Blend_L"),
            ("Leg_Foot_Blend_Pivot_L", "Leg_Foot_Blend_Aim_L"),
        )
        self.assertEqual(
            rigging.blend_internal_names("Tail_Blend"),
            ("Tail_Blend_Pivot", "Tail_Blend_Aim"),
        )


class _Constraints(list):
    def new(self, kind):
        constraint = SimpleNamespace(type=kind)
        self.append(constraint)
        return constraint


def _armature(names):
    bones = {
        name: SimpleNamespace(name=name, constraints=_Constraints(), parent=None)
        for name in names
    }
    return SimpleNamespace(pose=SimpleNamespace(bones=bones))


class TestWireDrivenBones(unittest.TestCase):
    """rigging.wire_driven_bones: the shares rigorous gives, keyed as they come."""

    def test_a_twist_bone_turns_by_its_share_of_the_bone_it_follows(self):
        armature = _armature(PARENTS)
        rigging.wire_driven_bones(armature, SYSTEMS)
        (upper,) = armature.pose.bones["Arm_Upper_Twist1_L"].constraints
        self.assertEqual(upper.subtarget, "Arm_Upper_L")
        self.assertEqual(upper.target_space, "LOCAL")
        self.assertAlmostEqual(upper.to_max_y_rot, -0.5 * math.pi)
        (lower,) = armature.pose.bones["Arm_Lower_Twist1_L"].constraints
        self.assertEqual(lower.subtarget, "Arm_Hand_L")
        self.assertEqual(lower.target_space, "LOCAL_OWNER_ORIENT")

    def test_a_blend_swings_and_twists_by_its_shares(self):
        armature = _armature(PARENTS)
        rigging.wire_driven_bones(armature, SYSTEMS)
        swing, twist = armature.pose.bones["Arm_Lower_Blend_L"].constraints
        self.assertEqual((swing.type, swing.influence), ("DAMPED_TRACK", 0.5))
        self.assertAlmostEqual(twist.to_max_y_rot, 0.5 * math.pi)

    def test_a_palm_is_left_to_reach_for_its_digit(self):
        armature = _armature(PARENTS)
        rigging.wire_driven_bones(armature, SYSTEMS)
        self.assertEqual(armature.pose.bones["Arm_Hand_Finger1_Palm_L"].constraints, [])

    def test_a_rig_without_interpolation_bones_wires_nothing(self):
        armature = _armature(PARENTS)
        rigging.wire_driven_bones(
            armature, [system for system in SYSTEMS if system["type"] == "chain"]
        )
        self.assertFalse(any(bone.constraints for bone in armature.pose.bones.values()))


class TestSpineTwist(unittest.TestCase):
    """rigging.hips_twist_sign: the hips control's twist set against the chest's."""

    def test_a_hips_control_pointing_down_twists_with_its_sign_flipped(self):
        self.assertEqual(rigging.hips_twist_sign((0, 0, -1), (0, 0.2, 1)), 1.0)

    def test_a_hips_control_pointing_up_takes_its_twist_away(self):
        self.assertEqual(rigging.hips_twist_sign((0, 0.1, 1), (0, 0.2, 1)), -1.0)


if __name__ == "__main__":
    unittest.main()
