"""Point tracks through a clip: (T, N, 2) pixel positions and (T, N) visibility for the start frame's seeds,
as a boolean (exact) or as the tracker's certainty from 0 to 1 (CoTracker).

``correspondence`` finds them in each frame with the surface correspondence model
(:mod:`assetgen.learn.corr`), trained on renders of characters; ``exact`` follows the seeds through a known animation (the benchmark's ground truth); ``cotracker``
tracks them through a video with CoTracker3 (offline), which follows any surface, so it suits any
anatomy. CoTracker runs from a pinned checkout (:mod:`assetgen.thirdparty`); its code and weights are
CC BY-NC 4.0.
"""
from __future__ import annotations

import numpy as np
import torch

from .camera import Seeds, project


def exact(rig, rotation: torch.Tensor, translation: torch.Tensor, seeds: Seeds, cam,
          tolerance: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Where the seeds are in each frame of a posed sequence, and whether the camera sees them (a depth
    test against the posed mesh, ``tolerance`` of the asset size)."""
    from ..preview import render_mesh

    with torch.no_grad():
        points = rig.pose_points(rig.point_basis(seeds.faces, seeds.bary), rotation, translation)
        verts = rig.pose_points(rig.vertex_basis(), rotation, translation)
        xy, z = project(points, cam)
    xy, z = xy.cpu().numpy(), z.cpu().numpy()
    visible = np.zeros(z.shape, dtype=bool)
    for t in range(len(xy)):
        _, _, depth = render_mesh(verts[t].cpu().numpy(), rig.faces, cam, shade=False, return_depth=True)
        depth = depth.numpy()
        px = np.floor(xy[t]).astype(int)
        inside = (px[:, 0] >= 0) & (px[:, 0] < cam.width) & (px[:, 1] >= 0) & (px[:, 1] < cam.height)
        d = np.full(len(px), -np.inf)
        d[inside] = depth[px[inside, 1], px[inside, 0]]
        visible[t] = inside & (z[t] <= d + tolerance * rig.size)
    return xy.astype(np.float32), visible


def cotracker(frames: np.ndarray, seeds: Seeds, device: str = "cuda", chunk: int = 2048,
              log=print) -> tuple[np.ndarray, np.ndarray]:
    """CoTracker3 (offline) on ``frames`` (T, H, W, 3) uint8, queried at the seeds on frame 0. Returns the
    tracks and, per point and frame, how sure CoTracker is that it sees the point (0 to 1).

    The model is run directly rather than through its predictor, which calls a point visible only above
    0.9 and drops the confidence it also predicts: a limb moving fast is often below that while in plain
    view, and a fit told it is hidden leaves it at rest. Here the visibility times the confidence, as
    CoTracker's own online predictor combines them, is kept as a weight. As in the offline predictor, the
    video is resized to the model's resolution and a 6 x 6 grid of support points goes with the queries."""
    import sys

    import torch.nn.functional as F

    from ..thirdparty import cotracker_dir, require_capture

    checkpoint = require_capture(log)
    if str(cotracker_dir()) not in sys.path:
        sys.path.insert(0, str(cotracker_dir()))
    from cotracker.models.core.model_utils import get_points_on_a_grid
    from cotracker.predictor import CoTrackerPredictor

    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    log(f"[capture] tracking {len(seeds.pixels)} points through {len(frames)} frames with CoTracker3 on {dev}")
    predictor = CoTrackerPredictor(checkpoint=None, window_len=60, v2=False)
    predictor.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model = predictor.model.to(dev).eval()
    h, w = predictor.interp_shape
    T, H, W = frames.shape[:3]
    video = torch.as_tensor(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float().to(dev)
    video = F.interpolate(video, (h, w), mode="bilinear", align_corners=True)[None]
    # CoTracker's coordinates put pixel centres on integers, and resize with corners aligned.
    to_model = torch.tensor([(w - 1) / (W - 1), (h - 1) / (H - 1)])
    q = torch.as_tensor(seeds.pixels - 0.5, dtype=torch.float32) * to_model
    support = get_points_on_a_grid(predictor.support_grid_size, (h, w))[0].cpu()
    tracks, seen = [], []
    with torch.no_grad():
        for i in range(0, len(q), chunk):
            part = torch.cat([q[i:i + chunk], support])
            queries = torch.cat([torch.zeros(len(part), 1), part], 1)[None].to(dev)
            xy, vis, conf, _ = model(video=video, queries=queries, iters=6)
            n = min(chunk, len(q) - i)
            xy, p = xy[0, :, :n].cpu(), (vis * conf)[0, :, :n].cpu()
            xy[0], p[0] = q[i:i + n], 1.0  # the query frame is where the points were placed
            tracks.append(xy / to_model + 0.5)
            seen.append(p)
    return torch.cat(tracks, 1).numpy().astype(np.float32), torch.cat(seen, 1).numpy().astype(np.float32)


_MODELS: dict = {}


def correspondence(frames: np.ndarray, seeds: Seeds, rig, cam, start_rgb: np.ndarray, start_mask: np.ndarray,
                   model_path, device: str = "cuda", log=print) -> tuple[np.ndarray, np.ndarray]:
    """The seeds found in every frame by the surface correspondence model at ``model_path``."""
    from ..learn import corr

    key = (str(model_path), device)
    if key not in _MODELS:
        _MODELS[key] = corr.load(model_path, device)
    return corr.track(_MODELS[key], frames, seeds, rig, cam, start_rgb, start_mask, log=log)


def track_with(name: str, frames: np.ndarray, seeds: Seeds, rig, cam, start_rgb: np.ndarray,
               start_mask: np.ndarray, device: str = "cuda", model_path=None, log=print):
    """Tracks by ``name``: "cotracker", or "corr" (the correspondence model at ``model_path``)."""
    if name == "corr":
        if not model_path:
            raise ValueError("the correspondence tracker needs a model: --corr-model, or ASSETGEN_CORR_MODEL")
        return correspondence(frames, seeds, rig, cam, start_rgb, start_mask, model_path, device, log)
    if name != "cotracker":
        raise ValueError(f"unknown tracker {name!r}: cotracker or corr")
    return cotracker(frames, seeds, device=device, log=log)
