"""A starting motion for the fitter, predicted from the tracks.

The fitter starts every clip from the rest pose and spends minutes finding the motion. This model reads
the same evidence, where each joint's points are in each camera's picture, frame by frame, and predicts
the motion, so the fitter starts near the answer and only refines it.

Rigs differ, so the model works per joint. Each joint is a token: where it sits in the rest pose and in the
skeleton, and, per camera, how far its points have moved in the picture since the start frame (in units
that do not depend on the camera's distance or the character's size) and how many of them are seen, with
the camera's orientation. Tokens attend to the other joints of the frame and to the same joint across the
clip. Per joint the model predicts how the bone has turned since the rest pose, in world space (a 6D
rotation), which any rig turns into its own local rotations (:func:`local_rotations`); the hub's token also
predicts how far the hub has moved.

Trained on the renders of :mod:`assetgen.learn.data`: characters in procedural or real motion seen from 1 to
3 random cameras, with tracker-like noise and dropped points.

    assetgen learn init-train --characters chars/ --out init.pt --steps 20000
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MAX_VIEWS = 3
VIEW_FEATURES = 4 + 9          # displacement (2), seen share, present, camera rotation (9)
JOINT_FEATURES = 9
FRAMES = 32


def rotation_6d(R: torch.Tensor) -> torch.Tensor:
    return R[..., :, :2].transpose(-1, -2).reshape(*R.shape[:-2], 6)


def from_6d(x: torch.Tensor) -> torch.Tensor:
    a, b = x[..., :3], x[..., 3:]
    e1 = torch.nn.functional.normalize(a, dim=-1)
    e2 = torch.nn.functional.normalize(b - (e1 * b).sum(-1, keepdim=True) * e1, dim=-1)
    return torch.stack([e1, e2, torch.linalg.cross(e1, e2)], -1)


def _rotations(M: torch.Tensor) -> torch.Tensor:
    R = M[..., :3, :3]
    return R / R.norm(dim=-2, keepdim=True).clamp_min(1e-9)


def world_deltas(rig, rotation: torch.Tensor, translation: torch.Tensor):
    """Per frame and joint, the bone's world rotation relative to its rest one (T, J, 3, 3), and the hub's
    world position relative to its rest one as a share of the size (T, 3)."""
    with torch.no_grad():
        rest = rig.world(*rig.zeros(1))[0]
    W = rig.world(rotation, translation)
    delta = _rotations(W) @ _rotations(rest).transpose(-1, -2)[None]
    hub = (W[:, rig.hub, :3, 3] - rest[None, rig.hub, :3, 3]) / rig.size
    return delta, hub


def local_rotations(rig, delta: torch.Tensor, hub: torch.Tensor):
    """The rig's own parameters (rotation (T, J, 3) axis-angle, hub translation (T, 3)) for world deltas: a
    joint's local rotation is its rest world rotation conjugating its parent's delta undone and its own."""
    from ..capture.rig import matrix_to_axis_angle

    with torch.no_grad():
        rest = rig.world(*rig.zeros(1))[0]
    Wr = _rotations(rest)
    rel = []
    for j in range(rig.n_joints):
        p = rig.parent[j]
        d = delta[:, j] if p < 0 else delta[:, p].transpose(-1, -2) @ delta[:, j]
        rel.append(Wr[j].T[None] @ d @ Wr[j][None])
    R = torch.stack(rel, 1)
    rotation = torch.as_tensor(matrix_to_axis_angle(R.detach().cpu().double().numpy()), dtype=rig.dtype,
                               device=rig.device)
    # The hub's translation is in its parent's frame: where the hub should be, seen from the posed parent.
    translation = torch.zeros(len(delta), 3, dtype=rig.dtype, device=rig.device)
    with torch.no_grad():
        posed = rig.world(rotation, translation)
        p = rig.parent[rig.hub]
        target = rest[rig.hub, :3, 3][None] + hub.to(rig.dtype) * rig.size
        frame = posed[:, p] if p >= 0 else rig.base[rig.hub][None].expand(len(delta), -1, -1)
        local = torch.linalg.solve(frame, torch.cat([target, torch.ones_like(target[:, :1])], -1)[..., None])[..., :3, 0]
        translation = local - rig.rest_translation[rig.hub][None]
    return rotation, translation


def joint_features(rig) -> torch.Tensor:
    """(J, JOINT_FEATURES): rest position from the hub and from the parent (sizes), depth in the skeleton,
    children, whether it is the hub, a leaf."""
    with torch.no_grad():
        rest = rig.world(*rig.zeros(1))[0][:, :3, 3]
    depth = np.zeros(rig.n_joints)
    for j in rig.order:
        p = rig.parent[j]
        depth[j] = 0 if p < 0 else depth[p] + 1
    children = np.bincount([p for p in rig.parent if p >= 0], minlength=rig.n_joints)
    rows = []
    for j in range(rig.n_joints):
        p = rig.parent[j]
        from_hub = (rest[j] - rest[rig.hub]) / rig.size
        from_parent = (rest[j] - rest[p]) / rig.size if p >= 0 else torch.zeros(3, dtype=rest.dtype, device=rest.device)
        rows.append(torch.cat([from_hub, from_parent, torch.tensor(
            [depth[j] / max(1, depth.max()), min(children[j], 4) / 4, float(j == rig.hub)],
            dtype=rest.dtype, device=rest.device)]))
    return torch.stack(rows).float()


def owners(rig, seeds) -> np.ndarray:
    """The joint each seed moves with most."""
    corner = rig.faces[seeds.faces][np.arange(len(seeds.faces)), seeds.bary.argmax(1)]
    return rig.vertex_joints[corner, rig.vertex_weights[corner].argmax(1)]


def view_features(rig, cam, owner: np.ndarray, tracks: np.ndarray, seen: np.ndarray) -> torch.Tensor:
    """(T, J, VIEW_FEATURES) for one camera: per joint, the seen-weighted mean displacement of its points
    since the first frame, in normalised image units times the camera's distance over the size (about the
    world distance across the picture, in sizes); the share of its points seen; and the camera's rotation."""
    T, J = len(tracks), rig.n_joints
    view = cam.view.double().cpu().numpy()
    centre = rig.world(*rig.zeros(1))[0][rig.hub, :3, 3].detach().cpu().double().numpy()
    depth = float((view[:3, :3] @ centre + view[:3, 3])[2])
    xy = (np.asarray(tracks, dtype=np.float64) - np.array([cam.cx, cam.cy])) / np.array([cam.fx, cam.fy])
    disp = (xy - xy[:1]) * depth / rig.size
    w = np.asarray(seen, dtype=np.float64)
    out = np.zeros((T, J, VIEW_FEATURES))
    for j in range(J):
        mine = owner == j
        if not mine.any():
            continue
        wj = w[:, mine]
        total = wj.sum(1, keepdims=True)
        out[:, j, :2] = (disp[:, mine] * wj[..., None]).sum(1) / np.maximum(total, 1e-6)
        out[:, j, 2] = wj.mean(1)
        out[:, j, 3] = 1.0
    out[:, :, 4:] = view[:3, :3].reshape(1, 1, 9)
    return torch.as_tensor(out, dtype=torch.float32)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.joints = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.time = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 3), nn.GELU(), nn.Linear(dim * 3, dim))

    def forward(self, x, joint_pad):            # x (B, T, J, D); joint_pad (B, J) True where padding
        B, T, J, D = x.shape
        q = self.n1(x).reshape(B * T, J, D)
        pad = joint_pad[:, None].expand(B, T, J).reshape(B * T, J)
        x = x + self.joints(q, q, q, key_padding_mask=pad, need_weights=False)[0].reshape(B, T, J, D)
        q = self.n2(x).transpose(1, 2).reshape(B * J, T, D)
        x = x + self.time(q, q, q, need_weights=False)[0].reshape(B, J, T, D).transpose(1, 2)
        return x + self.ff(self.n3(x))


class InitNet(nn.Module):
    def __init__(self, dim: int = 128, layers: int = 4):
        super().__init__()
        self.inp = nn.Linear(JOINT_FEATURES + MAX_VIEWS * VIEW_FEATURES, dim)
        self.time = nn.Parameter(torch.zeros(1, 256, 1, dim))
        self.blocks = nn.ModuleList([Block(dim) for _ in range(layers)])
        self.out = nn.Linear(dim, 6 + 3)

    def forward(self, joints, views, joint_pad):
        """joints (B, J, JOINT_FEATURES), views (B, T, J, MAX_VIEWS * VIEW_FEATURES) -> world rotation deltas
        (B, T, J, 3, 3) and the hub's displacement from every token (B, T, J, 3)."""
        B, T, J, _ = views.shape
        x = self.inp(torch.cat([joints[:, None].expand(B, T, J, -1), views], -1)) + self.time[:, :T]
        for block in self.blocks:
            x = block(x, joint_pad)
        y = self.out(x)
        identity = torch.tensor([1, 0, 0, 0, 1, 0], dtype=y.dtype, device=y.device)
        return from_6d(y[..., :6] + identity), y[..., 6:]


def predict(model: InitNet, rig, views, frames_at_once: int = 128):
    """A starting motion (rotation (T, J, 3), hub translation (T, 3)) for the fitter from ``views``
    (:class:`assetgen.capture.fit.View`, up to MAX_VIEWS)."""
    dev = next(model.parameters()).device
    feats = [view_features(rig, v.cam, owners(rig, v.seeds), v.tracks, v.visible) for v in views[:MAX_VIEWS]]
    T, J = feats[0].shape[:2]
    stacked = torch.zeros(T, J, MAX_VIEWS * VIEW_FEATURES)
    for k, f in enumerate(feats):
        stacked[..., k * VIEW_FEATURES:(k + 1) * VIEW_FEATURES] = f
    joints = joint_features(rig).to(dev)[None]
    deltas, hubs = [], []
    with torch.no_grad():
        for a in range(0, T, frames_at_once):
            d, h = model(joints, stacked[None, a:a + frames_at_once].to(dev), torch.zeros(1, J, dtype=torch.bool,
                                                                                          device=dev))
            deltas.append(d[0])
            hubs.append(h[0, :, rig.hub])
    delta = torch.cat(deltas).to(rig.device, rig.dtype)
    hub = torch.cat(hubs).to(rig.device, rig.dtype)
    delta[0] = torch.eye(3, dtype=rig.dtype, device=rig.device)    # the start frame is the rest pose
    hub[0] = 0
    return local_rotations(rig, delta, hub)


def _sample(char, rng: np.random.Generator, frames: int = FRAMES):
    """One training clip: features of 1-3 cameras on a character in motion, and the motion's world deltas."""
    from ..capture.camera import project, start_camera
    from ..capture.rig import from_animation
    from .data import procedural_motion

    rig, g = char.rig, char.glb
    if g.animations and rng.random() < 0.4:
        anim = int(rng.integers(len(g.animations)))
        times = (np.arange(frames) / 24.0) * rng.uniform(0.6, 1.4) % max(g.duration(anim), 1e-3)
        rot, tr = from_animation(rig, g, anim, times)
        ease = torch.as_tensor(np.clip(np.arange(frames) / 6, 0, 1), dtype=rot.dtype, device=rot.device)
        rot, tr = rot * ease[:, None, None], tr * ease[:, None]
    else:
        rot, tr = procedural_motion(rig, frames, rng, amplitude=rng.uniform(0.6, 2.0))
    rot[0], tr[0] = 0, 0
    n_views = int(rng.integers(1, MAX_VIEWS + 1))
    yaw0 = rng.uniform(-180, 180)
    yaws = [yaw0 + k * rng.uniform(60, 120) for k in range(n_views)]
    with torch.no_grad():
        n = len(char.rest)
        pick = rng.choice(n, min(n, 600), replace=False)
        P = rig.pose_points(rig.vertex_basis(pick), rot, tr)                   # (T, N, 3)
    owner = rig.vertex_joints[pick, rig.vertex_weights[pick].argmax(1)]
    feats = torch.zeros(frames, rig.n_joints, MAX_VIEWS * VIEW_FEATURES)
    for k, yaw in enumerate(yaws):
        cam = start_camera(char.rest, 640, 640, yaw_deg=yaw, elevation_deg=rng.uniform(0, 25))
        xy, z = project(P.float(), cam)
        xy = xy.cpu().numpy()
        # Points facing away are hidden; a tracker loses some more, and is noisy.
        centre = torch.as_tensor(char.rest.mean(0), dtype=P.dtype, device=P.device)
        eye = cam.position.to(P)
        facing = ((P - centre) * (eye - P)).sum(-1) > 0
        seen = facing.cpu().numpy() & (rng.random(facing.shape) > rng.uniform(0, 0.2))
        xy = xy + rng.normal(0, rng.uniform(0, 2.0), xy.shape)
        feats[..., k * VIEW_FEATURES:(k + 1) * VIEW_FEATURES] = view_features(
            rig, cam, owner, xy, seen.astype(np.float64))
    delta, hub = world_deltas(rig, rot, tr)
    return joint_features(rig), feats, delta.float(), hub.float()


def batch(chars, rng, n: int, frames: int = FRAMES):
    items = [_sample(chars[int(rng.integers(len(chars)))], rng, frames) for _ in range(n)]
    J = max(it[0].shape[0] for it in items)
    joints = torch.zeros(n, J, JOINT_FEATURES)
    views = torch.zeros(n, frames, J, MAX_VIEWS * VIEW_FEATURES)
    delta = torch.eye(3).repeat(n, frames, J, 1, 1)
    hub = torch.zeros(n, frames, 3)
    hub_index = torch.zeros(n, dtype=torch.long)
    pad = torch.ones(n, J, dtype=torch.bool)
    for i, (jf, vf, d, h) in enumerate(items):
        j = jf.shape[0]
        joints[i, :j], views[i, :, :j], delta[i, :, :j], hub[i] = jf.cpu(), vf, d.cpu(), h.cpu()
        pad[i, :j] = False
        hub_index[i] = int(torch.nonzero(jf[:, 8] > 0.5)[0])
    return joints, views, delta, hub, hub_index, pad


def loss(model, b, dev):
    joints, views, delta, hub, hub_index, pad = (x.to(dev) for x in b)
    pred, pred_hub = model(joints, views, pad)
    keep = (~pad)[:, None, :, None, None].float().expand_as(pred)
    l_rot = (((pred - delta) ** 2) * keep).sum() / keep.sum().clamp_min(1)     # per matrix entry
    hub_pred = pred_hub[torch.arange(len(hub_index), device=dev), :, hub_index]
    l_hub = (hub_pred - hub).abs().mean()
    return l_rot + l_hub, {"rotation": l_rot.item(), "hub": l_hub.item()}


def train(characters_dir: Path, out: Path, steps: int = 20000, batch_size: int = 16, lr: float = 3e-4,
          device: str = "cuda", seed: int = 0, resume: bool = True, log=print) -> Path:
    from . import data

    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    chars = data.characters(characters_dir, device=str(dev), log=log)
    log(f"[learn] training the motion initialiser on {len(chars)} characters on {dev}")
    model = InitNet().to(dev)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    start = 0
    if resume and out.exists():
        state = torch.load(out, map_location=dev)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        start = state.get("step", 0)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, lr, total_steps=steps, pct_start=0.05)
    for _ in range(start):
        sched.step()
    rng = np.random.default_rng(seed + start)
    t0, running = time.time(), {}
    for step in range(start, steps):
        value, parts = loss(model, batch(chars, rng, batch_size), dev)
        optim.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()
        for k, v in parts.items():
            running[k] = 0.98 * running.get(k, v) + 0.02 * v
        if (step + 1) % 100 == 0 or step + 1 == steps:
            # The loss is the mean squared difference of the rotation matrices' 9 entries: |dR|^2 = 4 (1 - cos a).
            rot_deg = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 9 * running["rotation"] / 4))))
            log(f"[learn] step {step + 1}/{steps}: rotation error about {rot_deg:.1f} degrees, hub "
                f"{running['hub']:.3f} sizes ({(time.time() - t0) / (step + 1 - start):.2f} s a step)")
        if (step + 1) % 1000 == 0 or step + 1 == steps:
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "optim": optim.state_dict(), "step": step + 1}, out)
    return out


def load(path: Path, device: str = "cuda") -> InitNet:
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    model = InitNet().to(dev)
    model.load_state_dict(torch.load(path, map_location=dev)["model"])
    return model.eval()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train the motion initialiser")
    ap.add_argument("--characters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args(argv)
    train(Path(a.characters), Path(a.out), a.steps, a.batch, a.lr, a.device, resume=not a.fresh)


if __name__ == "__main__":
    main()
