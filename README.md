# yello

Yello aims to make common Blender operations more efficient. You may wonder where the name Yello comes from. Blender is named after one song of the Swiss electronic band [Yello](https://en.wikipedia.org/wiki/Yello).

## Pre-requisites

- Blender >=3.6

## Installation

Drag and drop [this link](https://github.com/playsthetic/yello/archive/refs/heads/main.zip) on Blender's main window.

## Usage

Most of features will be found in the `Yello` tab on the right side of each 3D Viewport.
The plugin introduces a couple automated event handlers for opening or saving files.

## Features

### Shortcuts
- **Ctrl Tab**: Toggle pose mode on the active armature, in any keymap, including Industry Compatible, which has no shortcut for it.

Every shortcut Yello adds is listed in its add-on preferences, under Keymap, where it can be rebound or turned off.

### File
- **Make Writable**: Perform a Gitalong make-writable on the current file.
- **Open Containing Folder**: Open the folder containing the current file in the OS file browser.

### Modeling
- **Generate Inverted Hull**: Add an inverted-hull outline effect to selected meshes.
- **Slice Meshes with Collection**: Boolean-slice meshes using objects from a collection.
- **Export Mesh**: Export selected meshes and armatures to a single FBX.
- **Export Meshes**: Export selected meshes to individual FBX files.

### Rigging
- **Import Skeleton**: Import a glTF or GLB ready for Generate Control Rig. Bone shapes are skipped, each bone takes the length rigorous stores in its node's extras, else one fitted to its children, and the armature is left at rest. Two options in the file browser, both on by default: Apply Transforms applies the armature's transforms, such as Meshy's 0.01 scale, with its clips' translations scaled to match, and Keep Animations keeps the clips as actions instead of deleting them.
- **Show Deformers**: Show or hide all deforming bones together, in object, pose or edit mode. On the Show row with the two below, each button pressed while what it shows is on.
- **Show Control Rig**: Show or hide all control rig controls together, in object, pose or edit mode.
- **Show Control Influence**: While posing, tint the skin the active control moves in the control's color, fading with the weights.
- **Show In Front**: Draw the selected armatures in front of other objects, or stop, in object, pose or edit mode.
- **Create Bone Aligned Object**: Create an empty aligned to the active bone in pose mode.
- **Distribute Bones Evenly**: Straighten a chain and distribute bone lengths evenly.
- **Align Bones**: Align a bone chain to the plane formed by its first and last bone.
- **Align Bone Rolls**: Align the rolls of a selected bone chain.
- **Minimize Bone Roll**: Rotate the roll of selected bones by 90° steps until it is as close to zero as possible.
- **Generate Twist Bones**: Generate twist bone chains parented to the selected bones.
- **Generate Blend Bone**: Generate a blend bone that interpolates between two bones.
- **Transfer Weights**: Transfer vertex weights from one mesh to another.
- **Generate Control Rig**: Use Ollama to classify bones by anatomical role and generate a full control rig with IK legs, a spline-IK spine whose twist spreads evenly from the hips control to the chest control, and FK arms/fingers. Control shapes are fitted to the character's skin, with rings around the limbs, arcs wrapped front to back over the shoulders, two rounded triangles arched around the front and back of the chest, flatter loops around the pelvis pivot, headphones of two circles joined by an arc over the head, around the back of the neck, behind each ankle and around each toe, a lollipop for each foot roll, and solid balls for the knee swivels, each joined to its knee by a line. A finger's first control moves as well as turns, and the [rigorous](https://github.com/douglaslassance/rigorous) palm bone beside it, like `Arm_Hand_Finger1_Palm_L`, stretches from the hand to follow it, so the palm cups and spreads with the fingers. rigorous's twist bones, like `Arm_Upper_Twist1_L`, spread their segment's twist along it, and its blend bones, like `Arm_Hand_Blend_L`, take half the swing of the bone they sit beside, a wrist's or ankle's turn split about the forearm or shin, all by the shares rigorous keys when it retargets, and an elbow's or knee's blend, like `Arm_Lower_Blend_L`, takes half its lower segment's swing and twist. The twist, blend and palm bones sit in an Interpolation bone collection of their own, so they can be hidden together. Every other rigorous chain, like `Scarf_Joint1` to `Scarf_Joint4` or `Pocket_Joint_L`, found from the names alone, gets an FK control on each joint, ringed around the skin it carries and parented to the control that moves the bone it hangs from. The pelvis, hips, chest, neck and head controls sit on the midline, square to the character, with shapes that mirror onto themselves, and a finger's ring stops halfway to the next finger. Export Actions bakes the palms, twist, blend and chain bones with the other deform bones.
- **Remove Control Rig**: Remove all control bones and their constraints from the armature.

### Animation
- **Import Animation**: Match a source armature's bones to this skeleton's control rig using Ollama, bake the animation to keyframes, then remove the constraints.
- **Transfer Animation**: Transfer actions to selected armatures using Ollama-based bone matching. Copy rewrites the curves for rigs that share a rest pose, while Bake keys the motion from the source armature and compensates for different bone axes, rotation modes and proportions.
- **Export Animation**: Export the selection to an animated FBX.
- **Export Animated Mesh**: Export selected animated meshes to Alembic, or to a vertex animation texture. That is a GLB of the first frame, whose second UV map holds each vertex's texel, and a float EXR with every frame's world space positions. Normals are packed into the EXR's alpha by default, or go in its bottom half, in a separate `_normals.png`, or nowhere.
- **Export Actions**: Export all actions on the selected armature to GLB, baking deform bone transforms and excluding control rig bones.

### Shading
- **Smooth Normals**: Project normals from a smoothed copy of the mesh for a clean shading look.
- **Reset Normals**: Remove projected normals from the model.
- **Set Mesh Color Channel**: Set a specific vertex color channel on selected meshes.

## Development

### Requirements

- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Visual Studio Code

Open the project with Visual Studio Code and make sure to install the recommended extensions, most importantly [Blender Development](https://marketplace.visualstudio.com/items?itemName=JacquesLucke.blender-development). Once done, open a Visual Studio Code terminal and run:

```bash
uv sync
```

This creates a `.venv` with the development dependencies, which Visual Studio Code should now pick up.

Run the `Blender: Start` Visual Studio Command to launch Blender with the debugger.

When Yello runs from a git checkout, it reloads itself within a second of any change to its Python files, so Blender never needs a restart. A change that fails to load is printed to the console, and Yello tries again on the next change.

To run the same checks as CI:

```bash
uv run ruff format --check
uv run ruff check
uv run pytest
```
