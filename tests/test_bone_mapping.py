"""Offline tests for asking rigorous for a skeleton's systems, with its program mocked.

Run with: python -m pytest tests/test_bone_mapping.py -v
"""

import json
import subprocess
import unittest
from types import SimpleNamespace
from unittest import mock

from yello_ext import rigging, rigorous

SPINE = [{"type": "spine", "pelvis": "Hips", "vertebrae": ["Spine"]}]


def _finished(returncode: int, stdout: str, stderr: str) -> SimpleNamespace:
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class TestClassify(unittest.TestCase):
    """rigorous.classify: sending the bones and reading back the systems."""

    def test_sends_the_bones_as_json_on_stdin(self):
        said = "spine(1) read from its spec names"
        with mock.patch.object(
            rigorous.subprocess,
            "run",
            return_value=_finished(0, json.dumps(SPINE), said + "\n"),
        ) as run:
            systems, message = rigorous.classify(
                [("Hips", None), ("Spine", "Hips")], "/bin/rigorous"
            )
        self.assertEqual(systems, SPINE)
        self.assertEqual(message, said)
        arguments, options = run.call_args
        self.assertEqual(arguments[0], ["/bin/rigorous", "classify", "-", "--json"])
        self.assertEqual(
            json.loads(options["input"]),
            [{"name": "Hips", "parent": None}, {"name": "Spine", "parent": "Hips"}],
        )

    def test_missing_program_says_where_to_set_it(self):
        systems, message = rigorous.classify([("Hips", None)], None)
        self.assertIsNone(systems)
        self.assertIn("preferences", message)

    def test_failure_passes_on_what_rigorous_said(self):
        with mock.patch.object(
            rigorous.subprocess,
            "run",
            return_value=_finished(1, "", "error: cannot reach the model"),
        ):
            systems, message = rigorous.classify([("Hips", None)], "/bin/rigorous")
        self.assertIsNone(systems)
        self.assertEqual(message, "error: cannot reach the model")

    def test_timeout_is_reported(self):
        with mock.patch.object(
            rigorous.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired("rigorous", rigorous.TIMEOUT),
        ):
            systems, message = rigorous.classify([("Hips", None)], "/bin/rigorous")
        self.assertIsNone(systems)
        self.assertIn("could not run", message)

    def test_output_that_is_not_json_is_refused(self):
        with mock.patch.object(
            rigorous.subprocess, "run", return_value=_finished(0, "Hips", "")
        ):
            systems, message = rigorous.classify([("Hips", None)], "/bin/rigorous")
        self.assertIsNone(systems)
        self.assertIn("no systems", message)


class TestClassifySkeleton(unittest.TestCase):
    """rigging.classify_skeleton: reading the skeleton's bones off the armature."""

    def test_sends_names_and_parents_without_the_control_rig(self):
        hips = SimpleNamespace(name="Spine_Pelvis", parent=None)
        spine = SimpleNamespace(name="Spine_Joint1", parent=hips)
        control = SimpleNamespace(name="Spine_Pelvis_Control", parent=None)
        skeleton = SimpleNamespace(data=SimpleNamespace(bones=[hips, spine, control]))
        with (
            mock.patch.object(
                rigging, "is_rig_bone", side_effect=lambda bone: bone is control
            ),
            mock.patch.object(rigorous, "executable", return_value="/bin/rigorous"),
            mock.patch.object(
                rigorous, "classify", return_value=(None, "")
            ) as classify,
        ):
            rigging.classify_skeleton(skeleton)
        classify.assert_called_once_with(
            [("Spine_Pelvis", None), ("Spine_Joint1", "Spine_Pelvis")], "/bin/rigorous"
        )


class TestExtractBoneNames(unittest.TestCase):
    """rigging.extract_bone_names: flattening systems to deform bone names."""

    def test_collects_names_across_system_types(self):
        systems = [
            {"type": "spine", "pelvis": "Hips", "vertebrae": ["Spine", "Spine1"]},
            {
                "type": "arm",
                "side": "L",
                "shoulder": "LeftShoulder",
                "upper_arm": "LeftArm",
                "forearm": "LeftForeArm",
                "hand": "LeftHand",
            },
            {
                "type": "leg",
                "side": "R",
                "upper_leg": "RightUpLeg",
                "lower_leg": "RightLeg",
                "foot": "RightFoot",
                "toe": None,
            },
            {"type": "head", "neck": "Neck", "head": "Head"},
            {
                "type": "finger",
                "name": "index",
                "side": "L",
                "chain": ["LeftHandIndex1", "LeftHandIndex2"],
            },
        ]
        names = rigging.extract_bone_names(systems)
        self.assertEqual(
            names,
            {
                "Hips",
                "Spine",
                "Spine1",
                "LeftShoulder",
                "LeftArm",
                "LeftForeArm",
                "LeftHand",
                "RightUpLeg",
                "RightLeg",
                "RightFoot",
                "Neck",
                "Head",
                "LeftHandIndex1",
                "LeftHandIndex2",
            },
        )
        self.assertNotIn(None, names)


if __name__ == "__main__":
    unittest.main()
