# Unity Dual Quaternion Skinning

A single-component Unity implementation of dual quaternion skinning (DQS) for skinned meshes, with a configurable blend to linear skinning.

## Features
- Bone rotation and translation using dual quaternions
- Scale and shear handling
- Blend shapes, normals and tangents
- Unity Jobs, Burst and Mathematics
- Adjustable DQS amount and optional bounds updates

## Requirements
- Unity 2020.3 or newer (as targeted by the script; compatibility not independently tested)
- Burst and Mathematics packages, plus Unity Collections/Jobs support
- A skinned mesh with Read/Write enabled

## Setup
1. Install the required packages via Unity Package Manager.
2. Copy `Assets/Scripts/DualQuaternionSkinner.cs` into your Unity project.
3. Enable Read/Write on the model's import settings and apply.
4. Add `DualQuaternionSkinner` to the GameObject containing the SkinnedMeshRenderer.
5. Enter Play mode. Set DQS Amount to 0 to compare linear skinning, or 1 for DQS.

## Notes
The component creates a runtime mesh renderer and disables the original renderer while active. Use the component's context menu to log blend shape information. Call `RefreshMaterials()` if materials change at runtime.

This is a script-only repository, not a full Unity project. Test in your Unity version with your own rig, especially for scale, blend shapes and performance. No benchmark or visual results are included.
