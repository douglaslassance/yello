"""Offline tests for how the control rig reads rigorous's twist, blend and chain bones."""

import unittest

from yello_ext import rigging


class TestDrivenBone(unittest.TestCase):
    """rigging.driven_bone: the bone a twist or blend bone follows, its word and number."""

    def test_a_twist_bone_follows_its_segment(self):
        self.assertEqual(
            rigging.driven_bone("Arm_Upper_Twist1_L"), ("Arm_Upper_L", "Twist", 1)
        )

    def test_a_lone_twist_bone_counts_as_the_first(self):
        self.assertEqual(
            rigging.driven_bone("Leg_Lower_Twist_R"), ("Leg_Lower_R", "Twist", 1)
        )

    def test_a_blend_bone_follows_the_bone_it_sits_beside(self):
        self.assertEqual(
            rigging.driven_bone("Arm_Hand_Blend_L"), ("Arm_Hand_L", "Blend", 1)
        )

    def test_other_bones_are_not_driven(self):
        self.assertIsNone(rigging.driven_bone("Arm_Hand_Finger1_Palm_L"))
        self.assertIsNone(rigging.driven_bone("Arm_Upper_L"))

    def test_a_segments_part_drops_its_number_and_side(self):
        self.assertEqual(rigging.segment_word("Leg2_Upper2_R"), "Upper")

    def test_twist_blend_and_palm_bones_follow_their_limb(self):
        for name in (
            "Leg_Upper_Twist2_L",
            "Leg_Foot_Blend_L",
            "Arm_Hand_Finger1_Palm_R",
        ):
            self.assertTrue(rigging.is_driven(name), name)
        for name in ("Leg_Lower_L", "Arm_Hand_Thumb_Joint1_L", "Leg_Foot_Blend_Mch_L"):
            self.assertFalse(rigging.is_driven(name), name)


class TestLimbEndBlends(unittest.TestCase):
    """rigging.limb_end_of_blend and rigging.blend_mechanism_names: the wrist and ankle blends turned about their limb."""

    def test_only_wrist_and_ankle_blends_turn_about_their_limb(self):
        self.assertEqual(rigging.limb_end_of_blend("Leg_Foot_Blend_L"), "Leg_Foot_L")
        self.assertEqual(rigging.limb_end_of_blend("Arm2_Hand_Blend_R"), "Arm2_Hand_R")
        self.assertIsNone(rigging.limb_end_of_blend("Leg_Upper_Blend_L"))
        self.assertIsNone(rigging.limb_end_of_blend("Leg_Lower_Twist1_L"))

    def test_hidden_bones_keep_the_side_last(self):
        self.assertEqual(
            rigging.blend_mechanism_names("Leg_Foot_Blend_L"),
            ("Leg_Foot_Blend_Mch_L", "Leg_Foot_Blend_Aim_Mch_L"),
        )
        self.assertEqual(
            rigging.blend_mechanism_names("Tail_Blend"),
            ("Tail_Blend_Mch", "Tail_Blend_Aim_Mch"),
        )


class TestShares(unittest.TestCase):
    """rigging.twist_share and rigging.blend_twist: the shares rigorous keys."""

    def test_twist_bones_split_the_segment_evenly_from_its_top(self):
        shares = [rigging.twist_share(number, 3) for number in (1, 2, 3)]
        for share, expected in zip(shares, (1 / 6, 1 / 2, 5 / 6), strict=True):
            self.assertAlmostEqual(share, expected)

    def test_chained_twist_bones_each_turn_their_step_past_the_one_above(self):
        upper = [rigging.twist_step(number, 3, upper=True) for number in (1, 2, 3)]
        lower = [rigging.twist_step(number, 3, upper=False) for number in (1, 2, 3)]
        for got, want in zip(upper, [1 / 6 - 1, 1 / 3, 1 / 3]):
            self.assertAlmostEqual(got, want)
        for got, want in zip(lower, [1 / 6, 1 / 3, 1 / 3]):
            self.assertAlmostEqual(got, want)

    def test_a_blend_takes_a_quarter_twist_bone_from_its_side_of_the_joint(self):
        self.assertAlmostEqual(rigging.blend_twist("Upper", 3), 1 / 12)
        self.assertAlmostEqual(rigging.blend_twist("Hand", 3), 11 / 12)
        self.assertAlmostEqual(rigging.blend_twist("Foot", 0), 0.5)


class TestSpineTwist(unittest.TestCase):
    """rigging.hips_twist_sign: the hips control's twist set against the chest's."""

    def test_a_hips_control_pointing_down_twists_with_its_sign_flipped(self):
        self.assertEqual(rigging.hips_twist_sign((0, 0, -1), (0, 0.2, 1)), 1.0)

    def test_a_hips_control_pointing_up_takes_its_twist_away(self):
        self.assertEqual(rigging.hips_twist_sign((0, 0.1, 1), (0, 0.2, 1)), -1.0)


class TestLowerBlends(unittest.TestCase):
    """An elbow's or knee's blend bone takes half its lower segment's swing and twist."""

    def test_follows_its_lower_segment(self):
        self.assertEqual(
            rigging.driven_bone("Arm_Lower_Blend_L"), ("Arm_Lower_L", "Blend", 1)
        )
        self.assertEqual(
            rigging.driven_bone("Leg_Lower_Blend_R"), ("Leg_Lower_R", "Blend", 1)
        )

    def test_does_not_turn_about_its_limb_like_a_wrist(self):
        self.assertIsNone(rigging.limb_end_of_blend("Arm_Lower_Blend_L"))
        self.assertIsNone(rigging.limb_end_of_blend("Leg2_Lower_Blend_R"))

    def test_takes_half_its_segments_twist_however_many_twist_bones_it_has(self):
        for twists in (0, 1, 3):
            self.assertAlmostEqual(rigging.blend_twist("Lower", twists), 0.5)


class TestInterpolationBones(unittest.TestCase):
    """The bones the Interpolation collection holds, by rigging.interpolation_bone."""

    def test_holds_twist_blend_and_palm_bones_and_a_twist_chains_end(self):
        for name in (
            "Arm_Upper_Twist1_L",
            "Arm_Upper_Twist3_End_L",
            "Leg_Lower_Blend_R",
            "Arm_Hand_Finger2_Palm_L",
            "Tail_Blend",
        ):
            self.assertTrue(rigging.interpolation_bone(name), name)

    def test_leaves_out_the_bones_an_animator_poses(self):
        for name in (
            "Arm_Lower_L",
            "Arm_Hand_Finger2_Joint3_End_L",
            "Head_End",
            "Scarf_Joint2",
            "Leg_Foot_Blend_Mch_L",
        ):
            self.assertFalse(rigging.interpolation_bone(name), name)


class TestChains(unittest.TestCase):
    """Chains found from rigorous's names alone, by rigging.chain_joint and rigging.find_chains."""

    PARENTS = {
        "Root": None,
        "Spine_Pelvis": "Root",
        "Spine_Joint1": "Spine_Pelvis",
        "Belt_Joint": "Spine_Pelvis",
        "Head_Joint1": "Spine_Joint1",
        "Sunglasses_Joint": "Head_Joint1",
        "Scarf_Joint3": "Scarf_Joint2",
        "Scarf_Joint1": "Head_Joint1",
        "Scarf_Joint2": "Scarf_Joint1",
        "Scarf_Joint3_End": "Scarf_Joint3",
        "Leg_Upper_L": "Spine_Pelvis",
        "Leg_Upper_Twist1_L": "Leg_Upper_L",
        "Pocket_Joint_L": "Leg_Upper_Twist1_L",
        "Pocket_Joint_R": "Spine_Pelvis",
        "Hitbox_Joint": "Spine_Pelvis",
        "Arm_Hand_Finger1_Joint1_L": "Spine_Joint1",
    }

    def test_reads_the_system_side_and_number(self):
        self.assertEqual(rigging.chain_joint("Belt_Joint"), ("Belt", None, 1))
        self.assertEqual(rigging.chain_joint("Scarf_Joint4"), ("Scarf", None, 4))
        self.assertEqual(rigging.chain_joint("Pocket_Joint_L"), ("Pocket", "L", 1))
        self.assertEqual(rigging.chain_joint("Tail2_Joint3_R"), ("Tail2", "R", 3))

    def test_leaves_out_reserved_systems_digits_ends_and_kept_bones(self):
        for name in (
            "Spine_Joint2",
            "Head_Joint1",
            "Arm_Hand_Finger1_Joint1_L",
            "Scarf_Joint3_End",
            "Hitbox_Joint",
            "hitbox_Joint_L",
            "Belt_Joint_Mch",
        ):
            self.assertIsNone(rigging.chain_joint(name), name)

    def test_finds_each_chain_in_joint_order_with_the_bone_it_hangs_from(self):
        chains = {
            (chain["name"], chain["side"]): chain
            for chain in rigging.find_chains(self.PARENTS)
        }
        self.assertEqual(
            sorted(chains),
            [
                ("Belt", None),
                ("Pocket", "L"),
                ("Pocket", "R"),
                ("Scarf", None),
                ("Sunglasses", None),
            ],
        )
        scarf = chains[("Scarf", None)]
        self.assertEqual(
            scarf["chain"], ["Scarf_Joint1", "Scarf_Joint2", "Scarf_Joint3"]
        )
        self.assertEqual(scarf["parent"], "Head_Joint1")
        self.assertEqual(chains[("Pocket", "L")]["parent"], "Leg_Upper_Twist1_L")

    def test_skips_bones_another_system_claims(self):
        chains = rigging.find_chains(self.PARENTS, {"Belt_Joint"})
        self.assertNotIn("Belt", [chain["name"] for chain in chains])

    def test_a_chain_under_a_twist_bone_moves_with_its_limb(self):
        self.assertEqual(
            rigging.followed_limb("Leg_Upper_Twist1_L", self.PARENTS), "Leg_Upper_L"
        )
        self.assertEqual(
            rigging.followed_limb("Spine_Pelvis", self.PARENTS), "Spine_Pelvis"
        )

    def test_names_each_control_before_its_side(self):
        self.assertEqual(
            rigging.chain_control_name("Pocket_Joint_L"), "Pocket_Joint_Ctrl_L"
        )
        self.assertEqual(
            rigging.chain_control_name("Scarf_Joint2"), "Scarf_Joint2_Ctrl"
        )

    def test_each_control_moves_its_own_joint(self):
        chains = rigging.find_chains(self.PARENTS)
        self.assertEqual(
            rigging.control_influence_bones(chains, "Scarf_Joint2_Ctrl"),
            {"Scarf_Joint2"},
        )

    def test_its_joints_are_bones_the_rig_drives(self):
        chain = rigging.find_chains(self.PARENTS)[0]
        self.assertTrue(set(chain["chain"]) <= rigging.extract_bone_names([chain]))
