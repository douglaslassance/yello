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

Generate Control Rig runs rigorous, from the path set in Yello's add-on preferences or else the one on the `PATH`. Every shortcut Yello adds is listed in those preferences, under Keymap, where it can be rebound or turned off.

### File
- **Make Writable**: Perform a Gitalong make-writable on the current file.
- **Open Containing Folder**: Open the folder containing the current file in the OS file browser.

### Modeling
- **Generate Inverted Hull**: Add an inverted-hull outline effect to selected meshes.
- **Slice Meshes with Collection**: Boolean-slice meshes using objects from a collection.
- **Export Mesh**: Export selected meshes and armatures to a single FBX.
- **Export Meshes**: Export selected meshes to individual FBX files.

### Rigging
- **Import Skeleton**: Import a glTF or GLB ready for Generate Control Rig. Bone shapes are skipped, each bone takes the length rigorous stores in its node's extras, else one fitted to its children, and the armature is left at rest. A bone no mesh gives any weight stops deforming, like an upper arm whose twist bones carry its skin. Two options in the file browser, both on by default: Apply Transforms applies the armature's transforms, such as Meshy's 0.01 scale, with its clips' translations scaled to match, and Keep Animations keeps the clips as actions instead of deleting them.
- **Deformers**, **Mappables**, **Internals** and **Controls**: Show or hide each category of bones, in object, pose or edit mode, each button pressed while its category shows. Each is a bone collection of the same name, and a bone shows while any collection it belongs to does. Deformers carry the skin. Mappables are the skeleton's bones retargeting maps, every one but the twist, blend, palm and Misc bones, so an upper arm is one though only its twist bones carry skin, a hand is both and a Misc part like `Misc_Sunglasses` is only a deformer. Internals are the control rig's hidden bones and Controls its controls. An armature without the collections gets them the first time one of these is pressed.
- **Mesh**: Show or hide the meshes skinned to the selected armatures, as their eye in the outliner does.
- **Influence**: While posing, tint the skin the active bone moves, fading with the weights. A control tints all it moves in its color, and a deforming bone its own weights in the theme's active bone color.
- **Show In Front**: Draw the selected armatures in front of other objects, or stop, in object, pose or edit mode.
- **X-ray**: Turn the 3D view's own X-ray on or off, the one in its Shading popover, in Pose mode too.
- **Create Bone Aligned Object**: Create an empty aligned to the active bone in pose mode.
- **Distribute Bones Evenly**: Straighten a chain and distribute bone lengths evenly.
- **Align Bones**: Align a bone chain to the plane formed by its first and last bone.
- **Align Bone Rolls**: Align the rolls of a selected bone chain.
- **Minimize Bone Roll**: Rotate the roll of selected bones by 90° steps until it is as close to zero as possible.
- **Generate Twist Bones**: Generate twist bone chains parented to the selected bones.
- **Generate Blend Bone**: Generate a blend bone that interpolates between two bones.
- **Transfer Weights**: Transfer vertex weights from one mesh to another.
- **Generate Control Rig**: Ask [rigorous](https://github.com/douglaslassance/rigorous) which bones make the spine, head, arms, legs, fingers, chains and Misc parts, and which twist, blend and palm bones follow them, which it reads from its own names, a convention it knows or else its local model, and generate a full control rig with IK legs, a spline-IK spine whose twist spreads evenly from the hips control to the chest control, its curve bent so the vertebrae hold their rest, and FK arms/fingers. Control shapes are fitted to the character's skin, with rings around the limbs, arcs wrapped front to back over the shoulders, two rounded triangles arched around the front and back of the chest, flatter loops around the pelvis pivot, headphones of two circles joined by an arc over the head, around the back of the neck, behind each ankle and around each toe, a lollipop for each foot roll, and solid balls for the knee swivels, each joined to its knee by a line. Controls end in `_Control` before their side, like `Arm_Upper_Control_L`, the Internals are named for what they do, like the leg's IK target `Leg_Ankle_L` or the wrist blend's `Arm_Hand_Blend_Pivot_L` and `Arm_Hand_Blend_Aim_L`, and the skeleton keeps rigorous's names, none of them abbreviated. Each control takes the frame of the bone it moves and drives it directly. Where it can't, an Internal named after the bone with `Offset` before its side, like `Arm_Upper_Offset_L`, holds the bone's frame under it. Each leg's foot control carries three sliders, each at 0.5 to start. Stretch lets the leg grow past its length, 0.5 doubling it and 1 reaching the foot control wherever it goes, Squash thins a stretched leg to keep its volume, and Hang turns a lifted foot down toward the line of the leg, so pulling the pelvis up past the leg's reach lifts the feet off the ground and points their toes rather than tearing the ankles. Each knee's pole control carries Follow, at 0.5 to start, which at 1 moves and turns the pole with the foot control and at 0 leaves it with the root. The head control moves and turns the head, the neck reaching for it and taking half its twist, and its Squash thins the neck as the head pulls away and fattens it as the head pushes in. The chest control's Squash does the same for the spine. The shoulder, arm, hand and finger controls only turn, apart from a finger's first control, which moves as well, and the [rigorous](https://github.com/douglaslassance/rigorous) palm bone beside it, like `Arm_Hand_Finger1_Palm_L`, stretches from the hand to follow it, so the palm cups and spreads with the fingers. rigorous's twist bones, like `Arm_Upper_Twist1_L`, spread their segment's twist along it, and its blend bones, like `Arm_Hand_Blend_L`, take half the swing of the bone they sit beside, a wrist's or ankle's turn split about the forearm or shin, all by the shares rigorous gives with the systems, and an elbow's or knee's blend, like `Arm_Lower_Blend_L`, takes half its lower segment's swing and twist. Generate sorts every bone into the Deformers, Mappables, Internals and Controls collections and shows only the Controls and the mesh. Each chain rigorous finds, like `Scarf_Joint1` to `Scarf_Joint4`, and each part of the Misc system, like `Misc_Sunglasses`, gets an FK control on each joint, parented to the control that moves the bone it hangs from. A chain's control is ringed around the skin it carries, or for a chain of one joint or a Misc part framed by a rectangle aligned to its bone, the size of the accessory as the nearest orthographic view sees it. The pelvis, hips, chest and head controls sit on the midline, square to the character, with shapes that mirror onto themselves, and a finger's ring stops halfway to the next finger. A rig rigorous gives no twist, blend or palm bones, like a Mixamo one, has none wired. Export Actions bakes the palms, twist, blend and chain bones with the other deform bones and the Mappables.
- **Remove Control Rig**: Remove all control bones and their constraints from the armature.

### Animation
- **Export Animation**: Export the selection to an animated FBX.
- **Export Animated Mesh**: Export selected animated meshes to Alembic, or to a vertex animation texture. That is a GLB of the first frame, whose second UV map holds each vertex's texel, and a float EXR with every frame's world space positions. Normals are packed into the EXR's alpha by default, or go in its bottom half, in a separate `_normals.png`, or nowhere.
- **Export Actions**: Export all actions on the selected armature to GLB, baking the transforms of the deform bones and the Mappables and excluding control rig bones.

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
