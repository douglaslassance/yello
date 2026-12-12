# Yello

Yello aims to make common Blender operations more efficient. You may wonder where the name Yello comes from. Blender is named after one song of the Swiss electronic band [Yello](https://en.wikipedia.org/wiki/Yello).

## Requirements

- Blender >=4.2

## Install

Drag [this link](https://github.com/playsthetic/yello/archive/refs/heads/main.zip) on Blender's main window.

## Usage

Most of features will be found in the `Yello` tab on the right side of each 3D Viewport.
The plugin introduces a couple automated event handlers for opening or saving files.

## Features

### Shortcuts
- **Ctrl Tab**: Toggle pose mode on the active armature, in any keymap, including Industry Compatible, which has no shortcut for it.

Every shortcut Yello adds is listed in its add-on preferences, under Keymap, where it can be rebound or turned off.

### File
- **Make Writable**: Check out the current file with [Git Along](https://github.com/douglaslassance/git-along), Git LFS, Perforce or Plastic SCM. Exports do the same for the files they overwrite. Each system can be turned off in the add-on preferences, which saves time when it is never used.
- **Open Containing Folder**: Open the folder containing the current file in the OS file browser.

### Modeling
- **Generate Inverted Hull**: Add an inverted-hull outline effect to selected meshes.
- **Slice Meshes with Collection**: Boolean-slice meshes using objects from a collection.
- **Export Mesh**: Export selected meshes and armatures to a single FBX.
- **Export Meshes**: Export selected meshes to individual FBX files.

### Rigging
- **Create Bone Aligned Object**: Create an empty aligned to the active bone in pose mode.
- **Distribute Bones Evenly**: Straighten a chain and distribute bone lengths evenly.
- **Align Bones**: Align a bone chain to the plane formed by its first and last bone.
- **Align Bone Rolls**: Align the rolls of a selected bone chain.
- **Minimize Bone Roll**: Rotate the roll of selected bones by 90° steps until it is as close to zero as possible.
- **Generate Twist Bones**: Generate twist bone chains parented to the selected bones.
- **Generate Blend Bone**: Generate a blend bone that interpolates between two bones.
- **Transfer Weights**: Transfer vertex weights from one mesh to another.

### Animation
- **Export Animation**: Export the selection to an animated FBX.
- **Export Animated Mesh**: Export selected animated meshes to Alembic, or to a vertex animation texture. That is a GLB of the first frame, whose second UV map holds each vertex's texel, and a float EXR with every frame's world space positions. Normals are packed into the EXR's alpha by default, or go in its bottom half, in a separate `_normals.png`, or nowhere.
- **Export Actions**: Export all actions on the selected armature to GLB, baking the transforms of the deform bones and of the bones in a Mappables collection, and excluding control rig bones.

### Shading
- **Smooth Normals**: Project normals from a smoothed copy of the mesh for a clean shading look.
- **Reset Normals**: Remove projected normals from the model.
- **Set Mesh Color Channel**: Set a specific vertex color channel on selected meshes.

## Development

### Requirements

- Visual Studio Code
- [uv](https://docs.astral.sh/uv/getting-started/installation/), optional

Open the project with Visual Studio Code and make sure to install the recommended extensions, most importantly [Blender Development](https://marketplace.visualstudio.com/items?itemName=JacquesLucke.blender-development). Run the `Blender: Start` Visual Studio Code command to launch Blender with the debugger.

When Yello runs from a git checkout, it reloads itself within a second of any change to its Python files, so Blender never needs a restart. A change that fails to load is printed to the console, and Yello tries again on the next change.

Blender runs Yello with its own Python, so it needs nothing else. Running `uv sync` only helps the editor. It creates a `.venv` with [fake-bpy-module](https://github.com/nutti/fake-bpy-module), for autocompletion of Blender's API, and the Ruff version CI checks with, so formatting on save matches it.
