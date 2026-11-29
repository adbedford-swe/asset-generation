"""The character's silhouette in every frame, and how far a posed mesh is from it.

The start frame has a plain background and the video model is asked to keep it, so whatever differs from
the background is the character. That outline is a cue tracks do not give: a limb the tracker lost, or
followed with little certainty, still has to fill its part of the outline. Two distances, in pixels, both
zero for a perfect fit:

- outside: how far the posed mesh's points land outside the silhouette (a limb swung into empty space);
- uncovered: how far the silhouette's pixels are from the nearest posed point (a raised hand the mesh does
  not reach).
"""
from __future__ import annotations

import numpy as np
import torch


def masks(frames: np.ndarray, threshold: float = 0.12, background: np.ndarray | None = None) -> np.ndarray:
    """(T, H, W) bool: pixels that differ from the background colour (the median of the frames' borders) by
    more than ``threshold`` (RGB in [0, 1]); specks are removed and small holes filled."""
    from scipy.ndimage import binary_closing, binary_opening

    f = frames.astype(np.float32) / 255.0
    if background is None:
        border = np.concatenate([f[:, :4].reshape(-1, 3), f[:, -4:].reshape(-1, 3),
                                 f[:, :, :4].reshape(-1, 3), f[:, :, -4:].reshape(-1, 3)])
        background = np.median(border, axis=0)
    out = np.linalg.norm(f - background, axis=-1) > threshold
    return np.stack([binary_closing(binary_opening(m, iterations=1), iterations=2) for m in out])


class Silhouette:
    """Precomputed for every frame: the distance from each pixel to the silhouette, and a sample of its
    pixels."""

    def __init__(self, mask: np.ndarray, samples: int = 250, seed: int = 0, device="cpu", dtype=torch.float32):
        from scipy.ndimage import distance_transform_edt

        T, H, W = mask.shape
        self.size = (W, H)
        self.outside = torch.as_tensor(np.stack([distance_transform_edt(~m) for m in mask]), dtype=dtype,
                                       device=device)                                  # (T, H, W)
        rng = np.random.default_rng(seed)
        pts, valid = np.zeros((T, samples, 2), np.float32), np.zeros((T, samples), np.float32)
        for t, m in enumerate(mask):
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            pick = rng.choice(len(xs), samples, replace=len(xs) < samples)
            pts[t] = np.stack([xs[pick] + 0.5, ys[pick] + 0.5], 1)
            valid[t] = 1
        self.points = torch.as_tensor(pts, dtype=dtype, device=device)                  # (T, S, 2)
        self.valid = torch.as_tensor(valid, dtype=dtype, device=device)

    def distances(self, xy: torch.Tensor, frames: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean outside and uncovered distances (pixels) of projected points ``xy`` (F, N, 2) at ``frames``."""
        W, H = self.size
        grid = torch.stack([xy[..., 0] / W * 2 - 1, xy[..., 1] / H * 2 - 1], -1)[:, None]   # (F, 1, N, 2)
        outside = torch.nn.functional.grid_sample(self.outside[frames][:, None], grid, mode="bilinear",
                                                  padding_mode="border", align_corners=False)[:, 0, 0]
        nearest = torch.cdist(self.points[frames], xy).min(-1).values                        # (F, S)
        valid = self.valid[frames]
        uncovered = (nearest * valid).sum() / valid.sum().clamp_min(1)
        return outside.mean(), uncovered

    def frames(self, index: np.ndarray) -> "Silhouette":
        """The outlines of these frames, in this order (a clip's frames on another clip's timeline)."""
        index = np.asarray(index, dtype=np.int64)
        out = object.__new__(Silhouette)
        out.size, out.outside = self.size, self.outside[index]
        out.points, out.valid = self.points[index], self.valid[index]
        return out


def overlap(rig, rotation, translation, cam, mask: np.ndarray, every: int = 2) -> dict:
    """How well the fitted motion's outline matches the video's, frame by frame: intersection over union
    of the rendered mesh and ``mask`` (T, H, W), every ``every`` frames. A limb the fit left behind (an
    arm that stays down while the video waves it) shows as overlap falling while the motion goes on."""
    from ..preview import render_mesh

    with torch.no_grad():
        verts = rig.pose_points(rig.vertex_basis(), rotation, translation).cpu().numpy()
    ious = []
    for t in range(0, min(len(verts), len(mask)), every):
        drawn = render_mesh(verts[t], rig.faces, cam, shade=False)[1].numpy() > 0.5
        union = (drawn | mask[t]).sum()
        ious.append(float((drawn & mask[t]).sum() / union) if union else 1.0)
    ious = np.array(ious)
    return {"mean": round(float(ious.mean()), 4), "min": round(float(ious.min()), 4),
            "p10": round(float(np.percentile(ious, 10)), 4)}
