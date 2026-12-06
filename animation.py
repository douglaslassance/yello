import logging

import bpy

logger = logging.getLogger(__name__)


OBJECT_TRANSFORM_DATA_PATHS = {
    "location",
    "rotation_euler",
    "rotation_quaternion",
    "rotation_axis_angle",
    "scale",
    "delta_location",
    "delta_rotation_euler",
    "delta_rotation_quaternion",
    "delta_scale",
}


def get_action_bone_names(action: bpy.types.Action) -> list[str]:
    """Return the unique bone names referenced by pose bone fcurves in the action."""
    fcurves = get_action_fcurves(action)
    if fcurves is None:
        return []
    bone_names = []
    for fcurve in fcurves:
        if fcurve.data_path.startswith('pose.bones["'):
            name = fcurve.data_path.split('"')[1]
            if name not in bone_names:
                bone_names.append(name)
    return bone_names


def get_action_fcurves(action: bpy.types.Action):
    """Return the fcurves collection of an existing action.

    Supports both the legacy flat API (Blender < 4.4) where fcurves live
    directly on the action, and the layered API (Blender 4.4+) where they
    live on the first channelbag of the first strip of the first layer.
    Returns None if no fcurves collection is found.
    """
    if hasattr(action, "fcurves"):
        return action.fcurves
    for layer in action.layers:
        for strip in layer.strips:
            if hasattr(strip, "channelbags") and strip.channelbags:
                return strip.channelbags[0].fcurves
    return None


def get_object_transform_fcurves(action: bpy.types.Action) -> list[bpy.types.FCurve]:
    """Return the fcurves animating the object's own transform rather than its bones."""
    fcurves = get_action_fcurves(action)
    if fcurves is None:
        return []
    return [
        fcurve for fcurve in fcurves if fcurve.data_path in OBJECT_TRANSFORM_DATA_PATHS
    ]
