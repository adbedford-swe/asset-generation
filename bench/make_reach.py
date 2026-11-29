"""Make apeman_reach.glb: the apeman's rig reaching forward with both arms in turn, elbows bending.

A known motion that mostly moves the arms in depth for a camera in front of the character, which is what a
single camera gets wrong. Reproduces the committed file exactly.

    uv run python bench/make_reach.py [out.glb]
"""
import sys
from pathlib import Path

import numpy as np
import torch

from assetgen.capture import clip, motion
from assetgen.capture.rig import RigModel
from assetgen.gltf_anim import AnimatedGLB

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "clips" / "apeman_idle_rifle" / "waves_its_left_hand.glb"
FRAMES = 73
PERIOD = 36

# (upper arm, forearm, phase): chains 3->6->7->8->9 and 3->10->11->12->13
ARMS = ((7, 8, 0.0), (11, 12, np.pi))


def main(out: Path) -> None:
    g = AnimatedGLB(SOURCE)
    rig = RigModel(g)
    t = torch.arange(FRAMES, dtype=torch.float64)
    ease = torch.clamp(t / 12, max=1)
    rot, tr = (x.double() for x in rig.zeros(FRAMES))
    with torch.no_grad():
        rest = rig.world(*rig.zeros(1))[0, :, :3, :3].double()
    x = torch.tensor([1.0, 0, 0], dtype=torch.float64)

    def local_axis(j):
        a = rest[j].T @ x
        return a / torch.linalg.norm(a)

    for upper, fore, phase in ARMS:
        s = 0.5 - 0.5 * torch.cos(2 * np.pi * t / PERIOD + phase)
        rot[:, upper] = (-1.3 * s * ease)[:, None] * local_axis(upper)[None]
        rot[:, fore] = (-0.9 * s * ease)[:, None] * local_axis(fore)[None]
    m = motion.Motion(rot.float(), tr.float(), torch.zeros(FRAMES, 2))
    print(clip.write(SOURCE, RigModel(g), m, 24, out, name="reach"))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "apeman_reach.glb")
