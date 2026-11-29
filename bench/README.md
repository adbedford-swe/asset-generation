# Motion-from-video benchmark

`bash bench/rig.sh [steps]` trains the dedicated models on `characters/` (the correspondence model on
`cuda:0` while the initialiser trains on `cuda:1`), then fits `apeman_reach.glb` from two cameras at ±45°, six
ways:

- tracked by CoTracker or by the correspondence model;
- each of those starting from the rest pose or from the initialiser;
- each tracker again with a third camera overhead (`0@70`).

Every run writes `results/<run>/bench.json` and a side-on contact sheet. The script ends with a table of vertex
error as a share of the character's size, split into across and along the first camera, with the time taken and
the worst bones.

- `apeman_reach.glb`: the apeman's rig reaching forward with each arm in turn, elbows bending. It is a known
  motion that moves the arms mostly in depth. `make_reach.py` rebuilds it, byte for byte, from
  `clips/apeman_idle_rifle/waves_its_left_hand.glb`. For reference, standing still scores 1.81% on it, and a fit
  with exact tracks scores 0.11%.
- `characters/`: the training set.
  - `apeman.glb` and `genfox.glb` were made by this pipeline.
  - The rest are Khronos glTF sample models (github.com/KhronosGroup/glTF-Sample-Assets):
    - BrainStem, CesiumMan, RiggedFigure and RiggedSimple, CC-BY 4.0;
    - Fox: the model is CC0 (PixelMannen), the rigging and animation CC-BY 4.0 (tomkranis).
