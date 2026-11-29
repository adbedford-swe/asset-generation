"""Fit the rig's motion to point tracks.

Unknowns: every joint's rotation in every frame, the hub's translation, and the travel (below). The fit
minimises the distance between where each tracked surface point lands on the posed mesh and where its
track says it is (a robust loss, over visible points), plus:

- ground: the character stands on the ground its rest pose stands on. Nothing sinks below it, and a
  point resting on it does not slide. This is what pins depth: one camera cannot tell a limb swung
  towards it from one swung away, but a foot on the ground has one place along its pixel's ray.
- travel: a point resting on the ground may move by the frame's travel, a velocity along the ground
  shared by the whole body. A video whose camera follows the character shows planted feet sliding
  back at the character's speed; travel takes that up, and is that speed.
- smoothness: joint rotations, the hub's path and the travel accelerate little from frame to frame;
- economy: of the poses that explain the tracks, the one closest to rest.
- silhouette, when the frames' outlines are known (:mod:`assetgen.capture.silhouette`): the posed mesh stays
  inside each frame's outline and fills it, which holds limbs the tracker followed with little certainty.

The start frame is the render the tracks were seeded on, so it is pinned to the rest pose; so is the
last when the video was asked to end on that render too.

With several views (:func:`fit_views`), every camera's tracks pull on one skeleton. What one camera cannot
see, a limb swung towards or away from it, another camera at a different angle sees across its picture.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .camera import Seeds, project


@dataclass
class FitOptions:
    iterations: int = 2500
    lr: float = 0.03
    huber: float = 1.5           # pixels: the robust loss is quadratic below this, linear above
    smooth: float = 0.3          # acceleration of joint rotations (radians per frame squared)
    smooth_path: float = 0.3     # acceleration of the hub's path and of travel, in asset sizes
    economy: float = 0.02        # squared rotation away from rest
    depth: float = 2.0           # disagreement with the frames' relative depth (see depth.py)
    silhouette: float = 0.03     # per pixel of mesh outside the frames' outlines, and of outline left uncovered
    silhouette_points: int = 800
    ground: float = 200.0        # sinking below the ground, in asset sizes squared
    slide: float = 200.0         # sliding of points resting on the ground, in asset sizes squared
    slide_scale: float = 0.004   # a slide per frame, in asset sizes, past which the penalty only grows slowly
    contact_band: float = 0.015  # how close to the ground a point rests, as a share of the asset's size
    anchor_start: bool = True
    anchor_end: bool = False
    stages: int = 3              # coarse to fine in time: fit every 4th, 2nd, then every frame
    refine: int = 300            # L-BFGS iterations after the last stage (0: none)
    reject: float = 4.0          # drop observations off the fit by over this many times the median miss (0: never)
    reject_px: float = 3.0       # ... and by over this many pixels
    ground_points: int = 1500


@dataclass
class Fit:
    rotation: torch.Tensor       # (T, J, 3)
    translation: torch.Tensor    # (T, 3) the hub's, in its parent's frame
    travel: torch.Tensor         # (T, 2) ground velocity (x, z) per frame, world units per frame
    residual: np.ndarray         # (T,) mean pixel distance over visible points
    report: dict = field(default_factory=dict)


def _accel(x: torch.Tensor) -> torch.Tensor:
    return x[2:] - 2 * x[1:-1] + x[:-2] if len(x) > 2 else x[:0]


def _interpolate(x: torch.Tensor, frames: np.ndarray, T: int) -> torch.Tensor:
    """Values at ``frames`` (sorted, including 0 and T-1) linearly interpolated to every frame."""
    out = torch.empty(T, *x.shape[1:], dtype=x.dtype, device=x.device)
    for a, b, xa, xb in zip(frames[:-1], frames[1:], x[:-1], x[1:]):
        w = torch.linspace(0, 1, int(b - a) + 1, dtype=x.dtype, device=x.device)[:-1]
        out[a:b] = xa[None] + w.view(-1, *[1] * (x.dim() - 1)) * (xb - xa)[None]
    out[frames[-1]] = x[-1]
    return out


def ground_vertices(rig, count: int, seed: int = 0) -> np.ndarray:
    """Vertices that stand for the body against the ground: all of the lowest tenth, and a spread of
    the rest (anything may touch the ground: a knee, a tail, a body lying down)."""
    with torch.no_grad():
        rest = rig.pose_points(rig.vertex_basis(), *rig.zeros(1))[0].cpu().numpy()
    y = rest[:, 1]
    low = np.nonzero(y <= y.min() + 0.1 * np.ptp(y))[0]
    rng = np.random.default_rng(seed)
    if len(low) > count // 2:
        low = rng.choice(low, count // 2, replace=False)
    rest_idx = np.setdiff1d(np.arange(len(y)), low)
    spread = rng.choice(rest_idx, min(len(rest_idx), count - len(low)), replace=False)
    return np.concatenate([low, spread])


@dataclass
class View:
    """One camera's evidence: where it stands, the points seeded on its start frame, their tracks and how
    sure the tracker was of each, and optionally the frames' relative depth and outlines. Views of one
    performance share the skeleton; their tracks run on one timeline."""
    cam: object
    seeds: Seeds
    tracks: np.ndarray                  # (T, N, 2)
    visible: np.ndarray                 # (T, N) 0/1, or the tracker's certainty
    depth: np.ndarray | None = None     # (T, N) relative inverse depth at the tracks
    silhouette: object = None           # assetgen.capture.silhouette.Silhouette
    weight: float = 1.0                 # the view's say against the others


class _ViewTerms:
    def __init__(self, rig, view: View, opts: FitOptions):
        dev, dt = rig.device, rig.dtype
        self.view = view
        self.basis = rig.point_basis(view.seeds.faces, view.seeds.bary)
        self.target = torch.as_tensor(view.tracks, dtype=dt, device=dev)
        self.trust = torch.as_tensor(view.seeds.weights(), dtype=dt, device=dev)
        self.weight = torch.as_tensor(view.visible, dtype=dt, device=dev) * self.trust[None]
        self.observed = torch.as_tensor(view.depth, dtype=dt, device=dev) if view.depth is not None else None
        if view.silhouette is not None:
            rng = np.random.default_rng(1)
            n = len(rig.vertices)
            self.outline_basis = rig.vertex_basis(rng.choice(n, min(n, opts.silhouette_points), replace=False))


class Objective:
    """The fit's loss, by term, for a pose sequence at some of the clip's frames, over every view."""

    def __init__(self, rig, views: list[View], opts: FitOptions):
        self.rig, self.opts = rig, opts
        self.T = len(views[0].tracks)
        if any(len(v.tracks) != self.T for v in views):
            raise ValueError("every view's tracks must run on one timeline")
        self.views = [_ViewTerms(rig, v, opts) for v in views]
        self.ground_basis = rig.vertex_basis(ground_vertices(rig, opts.ground_points))
        self.scale = rig.size
        with torch.no_grad():
            self.floor = float(rig.pose_points(self.ground_basis, *rig.zeros(1))[0, :, 1].min())
        self.band = opts.contact_band * self.scale

    def terms(self, r: torch.Tensor, t: torch.Tensor, trav: torch.Tensor, frames: np.ndarray) -> dict:
        """Loss terms for rotations ``r``, hub translations ``t`` and travel ``trav`` at ``frames``."""
        o, rig, scale = self.opts, self.rig, self.scale
        stride = float(np.diff(frames).mean()) if len(frames) > 1 else 1.0
        gaps = torch.as_tensor(np.diff(frames), dtype=r.dtype, device=r.device)[:, None]
        tracks, total = 0.0, 0.0
        depth_terms, outline_terms = [], []
        for vt in self.views:
            share = vt.view.weight
            tgt, w = vt.target[frames], vt.weight[frames]
            xy, z = project(rig.pose_points(vt.basis, r, t), vt.view.cam)
            d = (xy - tgt).norm(dim=-1)
            robust = torch.where(d < o.huber, 0.5 * d * d / o.huber, d - 0.5 * o.huber)
            tracks = tracks + share * (robust * w).sum()
            total = total + share * w.sum()
            if vt.observed is not None and o.depth > 0:
                from .depth import affine_residual

                depth_terms.append(share * affine_residual(1 / z.clamp_min(1e-6), vt.observed[frames], w).mean())
            if vt.view.silhouette is not None and o.silhouette > 0:
                outline_xy, _ = project(rig.pose_points(vt.outline_basis, r, t), vt.view.cam)
                outside, uncovered = vt.view.silhouette.distances(outline_xy, frames)
                outline_terms.append(share * (outside + uncovered))
        shares = sum(vt.view.weight for vt in self.views)
        out = {"tracks": tracks / torch.as_tensor(total).clamp_min(1)}
        # Smoothness is per frame of the clip: a stride of s between fitted frames scales acceleration by s^2.
        out["smooth"] = o.smooth * (_accel(r) / stride ** 2).pow(2).sum(-1).mean()
        out["smooth_path"] = o.smooth_path * ((_accel(t / scale) / stride ** 2).pow(2).sum(-1).mean()
                                              + (_accel(trav / scale) / stride).pow(2).sum(-1).mean())
        out["economy"] = o.economy * r.pow(2).sum(-1).mean()
        if depth_terms:
            out["depth"] = o.depth * sum(depth_terms) / shares
        if outline_terms:
            out["silhouette"] = o.silhouette * sum(outline_terms) / shares
        g = rig.pose_points(self.ground_basis, r, t)
        height = g[..., 1] - self.floor
        out["ground"] = o.ground * (torch.relu(-height) / scale).pow(2).sum(-1).mean()
        # A point resting on the ground in two successive fitted frames moves only by the travel between them.
        rest_w = torch.exp(-torch.relu(height) / self.band)
        pair = torch.minimum(rest_w[1:], rest_w[:-1])
        step = g[1:, :, [0, 2]] - g[:-1, :, [0, 2]] - (trav[:-1] * gaps)[:, None]
        # Robust: a small slide costs its square, a large one only its logarithm, so where the tracks plainly
        # show a resting point sliding (a skid, a shuffle) they win rather than the fit hiding it in depth.
        s2 = (o.slide_scale / stride) ** 2
        slid = s2 * torch.log1p((step / scale).pow(2).sum(-1) / s2)
        out["slide"] = o.slide * (pair * slid).sum(-1).mean() / max(1.0, float(len(self.ground_basis)) / 100)
        return out


def _solve(objective: "Objective", rotation, translation, travel, frames: np.ndarray, opts: FitOptions,
           steps: int, refine: int):
    """Adam for ``steps``, then L-BFGS for ``refine`` iterations, on ``frames``; returns the solution
    interpolated to every frame."""
    T = objective.T
    dev, dt = rotation.device, rotation.dtype
    rot = rotation[frames].clone().requires_grad_(True)
    tr = translation[frames].clone().requires_grad_(True)
    trav = travel[frames].clone().requires_grad_(True)
    free = torch.ones(len(frames), 1, dtype=dt, device=dev)
    if opts.anchor_start:
        free[0] = 0
    if opts.anchor_end:
        free[-1] = 0

    def loss():
        return sum(objective.terms(rot * free[..., None], tr * free, trav, frames).values())

    optim = torch.optim.Adam([rot, tr, trav], lr=opts.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, max(1, steps), eta_min=opts.lr * 0.05)
    for _ in range(steps):
        optim.zero_grad()
        loss().backward()
        optim.step()
        sched.step()
    if refine:
        lbfgs = torch.optim.LBFGS([rot, tr, trav], lr=1.0, max_iter=refine, history_size=50,
                                  line_search_fn="strong_wolfe", tolerance_change=1e-12, tolerance_grad=1e-10)

        def closure():
            lbfgs.zero_grad()
            value = loss()
            value.backward()
            return value

        lbfgs.step(closure)
    with torch.no_grad():
        return (_interpolate((rot * free[..., None]).detach(), frames, T),
                _interpolate((tr * free).detach(), frames, T), _interpolate(trav.detach(), frames, T))


def fit(rig, seeds: Seeds, tracks: np.ndarray, visible: np.ndarray, cam, opts: FitOptions | None = None,
        depth: np.ndarray | None = None, silhouette=None, log=print) -> Fit:
    """One camera's tracks: see :func:`fit_views`. ``depth``: optional relative inverse depth (T, N) at the
    tracks (:mod:`assetgen.capture.depth`); ``silhouette``: optional outlines of the frames
    (:class:`assetgen.capture.silhouette.Silhouette`)."""
    return fit_views(rig, [View(cam, seeds, tracks, visible, depth, silhouette)], opts, log)


def misses(rig, vt: _ViewTerms, rotation, translation) -> np.ndarray:
    """How far (pixels) each of a view's tracked points is from where the fitted motion puts it, (T, N)."""
    with torch.no_grad():
        xy, _ = project(rig.pose_points(vt.basis, rotation, translation), vt.view.cam)
        return (xy - vt.target).norm(dim=-1).cpu().numpy()


def fit_views(rig, views: list[View], opts: FitOptions | None = None, log=print, start=None) -> Fit:
    """One skeleton's motion fitted to every view's tracks at once.

    Fitted coarse to fine in time. Then, with ``opts.reject``, each view's tracks are checked against the fit:
    a skeleton moves rigidly, so a point a tracker lost (it slid onto the background, or onto another limb)
    lands far from its track. Those observations, and tracks that are mostly that, are dropped and the clip
    is fitted again from where it got to. With several views, observations the other views contradict are
    dropped the same way. ``start`` (rotation (T, J, 3), hub translation (T, 3)), a motion predicted by
    :mod:`assetgen.learn.init` say, is where the fit begins instead of the rest pose."""
    opts = opts or FitOptions()
    objective = Objective(rig, views, opts)
    T = objective.T
    rotation, translation = rig.zeros(T)
    if start is not None:
        rotation = start[0].to(rotation)
        translation = start[1].to(translation)
    travel = torch.zeros(T, 2, dtype=rig.dtype, device=rig.device)
    levels = [2 ** k for k in reversed(range(max(1, opts.stages)))]
    for li, stride in enumerate(levels):
        frames = np.unique(np.r_[np.arange(0, T, stride), T - 1])
        last = li == len(levels) - 1
        rotation, translation, travel = _solve(objective, rotation, translation, travel, frames, opts,
                                               opts.iterations if last else opts.iterations // 2,
                                               opts.refine if last else 0)

    kept_all, vis_all, dropped = [], [], False
    for vi, vt in enumerate(objective.views):
        seen = np.asarray(vt.view.visible, dtype=np.float64)      # 0/1, or a tracker's certainty
        vis = seen > 0.5
        kept = vis.copy()
        if opts.reject > 0 and vis.any():
            d = misses(rig, vt, rotation, translation)
            limit = max(opts.reject_px, opts.reject * float(np.median(d[vis])))
            near = d < limit
            lost = np.array([np.median(d[:, n][vis[:, n]]) > limit if vis[:, n].any() else False
                             for n in range(d.shape[1])])
            near[:, lost] = False
            kept = vis & near
            if kept.sum() < vis.sum():
                where = f" in view {vi + 1}" if len(views) > 1 else ""
                log(f"[capture] dropped {1 - kept.sum() / vis.sum():.1%} of the tracked points{where} as lost "
                    f"(off the fit by over {limit:.1f} px; {int(lost.sum())} whole tracks)")
                vt.weight = torch.as_tensor(seen * near, dtype=rig.dtype, device=rig.device) * vt.trust[None]
                dropped = True
        kept_all.append(kept)
        vis_all.append(vis)
    if dropped:
        rotation, translation, travel = _solve(objective, rotation, translation, travel, np.arange(T), opts,
                                               opts.iterations // 2, opts.refine)

    with torch.no_grad():
        final = {k: float(v) for k, v in objective.terms(rotation, translation, travel, np.arange(T)).items()}
    per_view, residuals = [], []
    for vt, kept, vis in zip(objective.views, kept_all, vis_all):
        d = misses(rig, vt, rotation, translation)
        residual = np.array([d[t][kept[t]].mean() if kept[t].any() else np.nan for t in range(T)])
        residuals.append(residual)
        entry = {"kept_share": float(kept.sum() / max(1, vis.sum())),
                 "residual_px": {"mean": float(np.nanmean(residual)), "max": float(np.nanmax(residual)),
                                 "p90_points": float(np.percentile(d[kept], 90)) if kept.any() else None}}
        if len(views) > 1:
            # Which bones this view was overruled on: the share of its observations of each bone's points that
            # the other views contradicted (or the tracker lost), where it had any.
            seeds = vt.view.seeds
            corner = rig.faces[seeds.faces][np.arange(len(seeds.faces)), seeds.bary.argmax(1)]
            owner = rig.vertex_joints[corner, rig.vertex_weights[corner].argmax(1)]
            dropped = {}
            for j in np.unique(owner):
                seen_j = vis[:, owner == j]
                if seen_j.sum() >= 20:
                    share = 1 - kept[:, owner == j].sum() / seen_j.sum()
                    if share >= 0.05:
                        dropped[rig.names[j]] = round(float(share), 3)
            entry["dropped_by_bone"] = dict(sorted(dropped.items(), key=lambda kv: -kv[1]))
        per_view.append(entry)
    residual = np.nanmean(np.stack(residuals), axis=0)
    report = {"frames": T, "points": int(sum(len(v.seeds.pixels) for v in views)), "loss": final,
              "kept_share": float(sum(k.sum() for k in kept_all) / max(1, sum(v.sum() for v in vis_all))),
              "residual_px": {"mean": float(np.nanmean(residual)), "max": float(np.nanmax(residual)),
                              "p90_points": max((p["residual_px"]["p90_points"] or 0) for p in per_view)}}
    if len(views) > 1:
        report["views"] = per_view
    many = f" from {len(views)} views" if len(views) > 1 else ""
    log(f"[capture] fitted {T} frames{many}: kept tracks missed by {report['residual_px']['mean']:.2f} px on average")
    return Fit(rotation, translation, travel, residual, report)
