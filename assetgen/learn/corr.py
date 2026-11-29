"""Surface correspondence: for every pixel of a frame, which point of the character it shows.

A tracker follows pixels through time, so its errors pile up and a point it loses behind a hand stays lost.
Capture knows more than a tracker does: the character, and exactly where each point of it was in the start
frame. This model reads each frame on its own against that start frame and predicts, per pixel, the point's
rest-pose surface coordinates (:func:`assetgen.learn.data.rest_coordinates`) and whether the character is
there at all. Tracks then come from finding each seed's coordinates in every frame, frame by frame: nothing
drifts, and a point hidden in one frame is simply found again in the next.

The network: a small convolutional encoder for the frame, another for the start frame and its surface
coordinates, cross-attention at an eighth of the resolution from the frame's features to the start
frame's (so a limb that moved far is still found), and a decoder back to full resolution with the frame's
own features as skips.

    assetgen learn corr-train --characters chars/ --out corr.pt --steps 20000
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 256


def _block(cin: int, cout: int, stride: int) -> nn.Module:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(8, cout), nn.GELU())


class Encoder(nn.Module):
    def __init__(self, cin: int, widths=(32, 64, 128, 192)):
        super().__init__()
        self.stages = nn.ModuleList()
        c = cin
        for i, w in enumerate(widths):
            self.stages.append(_block(c, w, 1 if i == 0 else 2))
            c = w

    def forward(self, x):
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips      # 1, 1/2, 1/4, 1/8 resolution


def _positions(h: int, w: int, dim: int, device) -> torch.Tensor:
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=device), torch.linspace(-1, 1, w, device=device),
                          indexing="ij")
    freqs = torch.arange(dim // 4, device=device).float()
    freqs = (2.0 ** freqs) * math.pi / 2 ** (dim // 4 - 1) * 8
    parts = [torch.sin(x[..., None] * freqs), torch.cos(x[..., None] * freqs),
             torch.sin(y[..., None] * freqs), torch.cos(y[..., None] * freqs)]
    return torch.cat(parts, -1).reshape(h * w, dim)


class Fuse(nn.Module):
    """Frame tokens attend to start-frame tokens, then to each other."""

    def __init__(self, dim: int, heads: int = 6):
        super().__init__()
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.self_ = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n1, self.n2, self.n3, self.n4 = (nn.LayerNorm(dim) for _ in range(4))
        self.ff = nn.Sequential(nn.Linear(dim, dim * 3), nn.GELU(), nn.Linear(dim * 3, dim))

    def forward(self, f, s):
        q = self.n1(f)
        f = f + self.cross(q, self.n2(s), self.n2(s), need_weights=False)[0]
        q = self.n3(f)
        f = f + self.self_(q, q, q, need_weights=False)[0]
        return f + self.ff(self.n4(f))


class CorrNet(nn.Module):
    def __init__(self, layers: int = 4, widths=(32, 64, 128, 192)):
        super().__init__()
        dim = widths[-1]
        self.frame_enc = Encoder(3, widths)
        self.start_enc = Encoder(3 + 3 + 1, widths)
        self.fuse = nn.ModuleList([Fuse(dim) for _ in range(layers)])
        self.up = nn.ModuleList()
        c = dim
        for skip in reversed(widths[:-1]):
            self.up.append(nn.Sequential(nn.Conv2d(c + skip, skip, 3, 1, 1), nn.GroupNorm(8, skip), nn.GELU(),
                                         nn.Conv2d(skip, skip, 3, 1, 1), nn.GroupNorm(8, skip), nn.GELU()))
            c = skip
        self.head = nn.Conv2d(c, 4, 1)

    def forward(self, frame, start_rgb, start_coords, start_mask):
        """Inputs (B, C, H, W) in [0, 1]; returns surface coordinates (B, 3, H, W) in [0, 1] and the logit of
        the character being at each pixel (B, 1, H, W)."""
        fs = self.frame_enc(frame * 2 - 1)
        ss = self.start_enc(torch.cat([start_rgb * 2 - 1, start_coords * 2 - 1, start_mask * 2 - 1], 1))
        f, s = fs[-1], ss[-1]
        B, C, h, w = f.shape
        pos = _positions(h, w, C, f.device)[None]
        ft = f.flatten(2).transpose(1, 2) + pos
        st = s.flatten(2).transpose(1, 2) + pos
        for layer in self.fuse:
            ft = layer(ft, st)
        x = ft.transpose(1, 2).reshape(B, C, h, w)
        for up, skip in zip(self.up, reversed(fs[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = up(torch.cat([x, skip], 1))
        out = self.head(x)
        return torch.sigmoid(out[:, :3]), out[:, 3:]


def loss(model: CorrNet, b: dict) -> tuple[torch.Tensor, dict]:
    coords, logit = model(b["frame_rgb"], b["start_rgb"], b["start_coords"], b["start_mask"])
    fg = b["frame_mask"]
    l_coords = ((coords - b["frame_coords"]).abs().sum(1, keepdim=True) * fg).sum() / fg.sum().clamp_min(1)
    l_mask = F.binary_cross_entropy_with_logits(logit, fg)
    return l_coords + 0.5 * l_mask, {"coords": l_coords.item(), "mask": l_mask.item()}


def train(characters_dir: Path, out: Path, steps: int = 20000, batch_size: int = 8, lr: float = 3e-4,
          device: str = "cuda", size: int = SIZE, seed: int = 0, resume: bool = True, log=print) -> Path:
    from . import data

    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    chars = data.characters(characters_dir, device=str(dev), log=log)
    if not chars:
        raise SystemExit(f"no skinned characters under {characters_dir}")
    log(f"[learn] training surface correspondence on {len(chars)} characters "
        f"({', '.join(c.path.stem for c in chars)}) on {dev}")
    model = CorrNet().to(dev)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    start = 0
    if resume and out.exists():
        state = torch.load(out, map_location=dev)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        start = state.get("step", 0)
        log(f"[learn] resuming from step {start}")
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, lr, total_steps=steps, pct_start=0.05)
    for _ in range(start):
        sched.step()
    rng = np.random.default_rng(seed + start)
    t0, running = time.time(), {}
    for step in range(start, steps):
        b = {k: v.to(dev) for k, v in data.batch(chars, rng, batch_size, size).items()}
        value, parts = loss(model, b)
        optim.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        sched.step()
        for k, v in parts.items():
            running[k] = 0.98 * running.get(k, v) + 0.02 * v
        if (step + 1) % 100 == 0 or step + 1 == steps:
            log(f"[learn] step {step + 1}/{steps}: coordinate error {running['coords']:.4f}, "
                f"mask {running['mask']:.4f} ({(time.time() - t0) / (step + 1 - start):.2f} s a step)")
        if (step + 1) % 1000 == 0 or step + 1 == steps:
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "optim": optim.state_dict(), "step": step + 1,
                        "size": size}, out)
    return out


def load(path: Path, device: str = "cuda") -> CorrNet:
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    model = CorrNet().to(dev)
    model.load_state_dict(torch.load(path, map_location=dev)["model"])
    return model.eval()


def _square(img: np.ndarray, size: int) -> torch.Tensor:
    t = torch.as_tensor(np.ascontiguousarray(img), dtype=torch.float32)
    if t.dim() == 2:
        t = t[..., None]
    t = t.permute(2, 0, 1)[None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)


def track(model: CorrNet, frames: np.ndarray, seeds, rig, cam, start_rgb: np.ndarray, start_mask: np.ndarray,
          size: int = SIZE, radius: float = 0.015, batch_frames: int = 8, log=print):
    """Tracks (T, N, 2) and certainties (T, N) for ``seeds`` through ``frames`` (T, H, W, 3) uint8: each
    seed found in each frame where the predicted surface coordinates come closest to its own, refined over
    the pixels within ``radius`` of them. Certainty falls off with that closest distance and with how sure
    the model is the character is there."""
    from .data import rest_coordinates

    dev = next(model.parameters()).device
    T, H, W = frames.shape[:3]
    with torch.no_grad():
        rest = rig.pose_points(rig.vertex_basis(), *rig.zeros(1))[0].cpu().numpy()
        points = rig.pose_points(rig.point_basis(seeds.faces, seeds.bary), *rig.zeros(1))[0].cpu().numpy()
    target = torch.as_tensor(rest_coordinates(rest, points), dtype=torch.float32, device=dev)       # (N, 3)
    from ..preview import render_mesh

    start_coords, _ = render_mesh(rest, rig.faces, cam, vertex_colors=rest_coordinates(rest), background=(0, 0, 0),
                                  shade=False)
    s_rgb = _square(start_rgb, size).to(dev)
    s_coords = _square(start_coords.numpy(), size).to(dev)
    s_mask = _square(start_mask.astype(np.float32), size).to(dev)
    sx, sy = W / size, H / size
    tracks = np.zeros((T, len(target), 2), np.float32)
    certainty = np.zeros((T, len(target)), np.float32)
    log(f"[capture] finding {len(target)} points in {T} frames with the correspondence model on {dev}")
    with torch.no_grad():
        for a in range(0, T, batch_frames):
            chunk = torch.cat([_square(f.astype(np.float32) / 255, size) for f in frames[a:a + batch_frames]]).to(dev)
            n = len(chunk)
            coords, logit = model(chunk, s_rgb.expand(n, -1, -1, -1), s_coords.expand(n, -1, -1, -1),
                                  s_mask.expand(n, -1, -1, -1))
            fg = torch.sigmoid(logit)[:, 0]                                                  # (n, h, w)
            ys, xs = torch.meshgrid(torch.arange(size, device=dev), torch.arange(size, device=dev), indexing="ij")
            for i in range(n):
                keep = fg[i] > 0.5
                if keep.sum() < 4:
                    continue
                c = coords[i].permute(1, 2, 0)[keep]                                          # (P, 3)
                px = torch.stack([xs[keep], ys[keep]], 1).float() + 0.5                       # (P, 2)
                conf = fg[i][keep]
                for k in range(0, len(target), 1024):
                    d = torch.cdist(target[k:k + 1024], c)                                    # (n_k, P)
                    best = d.min(1)
                    w = torch.exp(-(d / radius) ** 2) * (d < 2 * radius) * conf[None]
                    w_sum = w.sum(1, keepdim=True)
                    near = (w @ px) / w_sum.clamp_min(1e-9)
                    fallback = px[best.indices]
                    loc = torch.where(w_sum > 1e-6, near, fallback)
                    tracks[a + i, k:k + 1024] = (loc * torch.tensor([sx, sy], device=dev)).cpu().numpy()
                    sure = torch.exp(-(best.values / radius) ** 2) * conf[best.indices]
                    certainty[a + i, k:k + 1024] = sure.cpu().numpy()
    tracks[0] = seeds.pixels                     # the start frame is where the seeds were placed
    certainty[0] = 1.0
    return tracks, certainty


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train the surface correspondence model")
    ap.add_argument("--characters", required=True, help="a folder of skinned .glb characters")
    ap.add_argument("--out", required=True, help="the model file (resumed if it exists)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fresh", action="store_true", help="start again rather than resume")
    a = ap.parse_args(argv)
    train(Path(a.characters), Path(a.out), a.steps, a.batch, a.lr, a.device, a.size, resume=not a.fresh)


if __name__ == "__main__":
    main()
