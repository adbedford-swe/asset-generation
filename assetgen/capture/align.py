"""Separate clips of one motion, from different angles, put on one timeline.

Clips generated one at a time are separate performances: the same motion, but each with its own timing.
Before their tracks can pull on one skeleton, each clip's frames are matched to a reference clip's.

What to match on: a clip fitted on its own is unsure of depth along its camera's line of sight, but a camera
about level with the character sees heights across its picture, so how high each joint is, frame by frame,
is about as reliable from one angle as from another. Dynamic time warping on joint heights (and how fast
they change) finds, for every frame of the reference, the frame of the other clip at the same point of the
motion.
"""
from __future__ import annotations

import numpy as np
import torch


def height_features(rig, rotation: torch.Tensor, translation: torch.Tensor) -> np.ndarray:
    """Per frame: every joint's height and vertical speed, as shares of the asset's size, (T, 2J)."""
    with torch.no_grad():
        world = rig.world(rotation, translation)[..., 1, 3].cpu().double().numpy()      # (T, J) heights
    h = world / rig.size
    v = np.gradient(h, axis=0)
    return np.concatenate([h, 4.0 * v], axis=1)


def dtw(a: np.ndarray, b: np.ndarray, band: float = 0.3) -> np.ndarray:
    """The warping path between feature sequences ``a`` (Ta, F) and ``b`` (Tb, F), both ends fixed, within a
    band of ``band`` of the longer length around the diagonal. Returns (P, 2) index pairs."""
    Ta, Tb = len(a), len(b)
    cost = np.linalg.norm(a[:, None] - b[None], axis=-1)
    width = max(2, int(band * max(Ta, Tb)))
    acc = np.full((Ta + 1, Tb + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, Ta + 1):
        centre = (i - 1) * (Tb - 1) / max(1, Ta - 1)
        lo, hi = max(1, int(centre) - width + 1), min(Tb, int(centre) + width + 1)
        for j in range(lo, hi + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
    path, i, j = [], Ta, Tb
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = np.argmin([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]])
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return np.array(path[::-1])


def warp(a: np.ndarray, b: np.ndarray, band: float = 0.3, smooth: int = 5) -> np.ndarray:
    """For every frame of ``a``, the (fractional) frame of ``b`` at the same point of the motion: the DTW path
    averaged per frame of ``a``, smoothed, and kept increasing."""
    path = dtw(a, b, band)
    Ta = len(a)
    where = np.array([path[path[:, 0] == i, 1].mean() for i in range(Ta)])
    if smooth > 1 and Ta > smooth:
        kernel = np.ones(smooth) / smooth
        padded = np.r_[np.full(smooth // 2, where[0]), where, np.full(smooth // 2, where[-1])]
        where = np.convolve(padded, kernel, mode="valid")[:Ta]
    where = np.maximum.accumulate(where)
    where[0], where[-1] = 0.0, len(b) - 1.0
    return where


def resample(values: np.ndarray, where: np.ndarray) -> np.ndarray:
    """``values`` (T, ...) at fractional frames ``where``, linearly interpolated."""
    lo = np.clip(np.floor(where).astype(int), 0, len(values) - 1)
    hi = np.clip(lo + 1, 0, len(values) - 1)
    u = (where - lo).reshape(-1, *[1] * (values.ndim - 1))
    return (1 - u) * values[lo] + u * values[hi]


def align_views(rig, views: list, opts=None, log=print) -> tuple[list, list[np.ndarray]]:
    """``views`` of separate performances (each on its own timeline) on the first one's timeline: each fitted
    on its own, matched to the first by :func:`warp` on joint heights, and its tracks, certainties, depths
    and outlines resampled. Returns the aligned views and, per view, the frame of its own clip each frame of
    the first maps to."""
    from dataclasses import replace

    from .fit import FitOptions, fit_views

    opts = opts or FitOptions()
    quick = replace(opts, iterations=max(200, opts.iterations // 3), refine=min(opts.refine, 100), reject=0.0)
    features = []
    for k, v in enumerate(views):
        alone = fit_views(rig, [v], quick, log=lambda *_: None)
        features.append(height_features(rig, alone.rotation, alone.translation))
    aligned, maps = [views[0]], [np.arange(len(views[0].tracks), dtype=np.float64)]
    for k, v in enumerate(views[1:], start=1):
        where = warp(features[0], features[k])
        nearest = np.clip(np.round(where).astype(int), 0, len(v.tracks) - 1)
        stretch = np.diff(where)
        log(f"[capture] clip {k + 1} lined up with clip 1: its {len(v.tracks)} frames over clip 1's "
            f"{len(views[0].tracks)}, running {stretch.min():.2f} to {stretch.max():.2f} times as fast")
        aligned.append(replace(
            v, tracks=resample(np.asarray(v.tracks, dtype=np.float64), where).astype(np.float32),
            visible=resample(np.asarray(v.visible, dtype=np.float64), where).astype(np.float32),
            depth=None if v.depth is None else resample(np.asarray(v.depth, dtype=np.float64), where),
            silhouette=None if v.silhouette is None else v.silhouette.frames(nearest)))
        maps.append(where)
    return aligned, maps
