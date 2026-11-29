"""Training data with exact labels, rendered from any skinned character.

A sample is a character seen by one static camera: its start frame (the rest pose, as capture renders it)
and a later frame of it moving, each with its colour image and its *surface coordinates*: for every pixel,
where the point it shows sits on the rest-pose character, scaled into the unit cube (``rest_coordinates``).
Those coordinates name a surface point the same way in every frame, so they are what a correspondence
model learns to read off a frame.

What varies, so that a model learns to match a character to its own start frame rather than to remember
a few characters:

- motion: the character's own animations when it has any, and smooth random motion of every joint
  (several slow waves per joint, larger towards the extremities);
- appearance: its own texture, recoloured, or a procedural texture (multi-scale noise in colour patches);
  a light from a random direction; slightly off-white backgrounds; blur and noise;
- shape: the posed character stretched along each axis by up to a quarter, so proportions vary;
- camera: any angle round the character, 0 to 25 degrees above, the character filling 45 to 75% of the
  frame, sometimes shifted by a few pixels between the two frames.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..capture.camera import start_camera
from ..capture.rig import RigModel, from_animation
from ..gltf_anim import AnimatedGLB
from ..preview import render_mesh
from ..splats import Camera


@dataclass(eq=False)
class Character:
    path: Path
    glb: AnimatedGLB
    rig: RigModel
    rest: np.ndarray                    # (V, 3) rest-pose vertices
    coords: np.ndarray                  # (V, 3) rest_coordinates of the vertices, in [0, 1]
    basis: torch.Tensor = field(repr=False, default=None)
    texture: torch.Tensor | None = field(repr=False, default=None)   # (H, W, 3) float in [0, 1], at most 512 px
    uvs: torch.Tensor | None = field(repr=False, default=None)
    gpu_coords: torch.Tensor | None = field(repr=False, default=None)

    @property
    def faces(self) -> np.ndarray:
        return self.rig.faces


def rest_coordinates(rest: np.ndarray, points: np.ndarray | None = None) -> np.ndarray:
    """Points (default the rest vertices) in the rest pose's bounding box scaled uniformly into the unit
    cube, centred: the surface coordinates a correspondence model predicts."""
    lo, hi = rest.min(0), rest.max(0)
    centre, size = (lo + hi) / 2, float((hi - lo).max()) or 1.0
    p = rest if points is None else points
    return np.clip((p - centre) / size + 0.5, 0.0, 1.0)


def load_character(path: Path, device: str = "cpu") -> Character:
    g = AnimatedGLB(path)
    rig = RigModel(g, device=device)
    with torch.no_grad():
        basis = rig.vertex_basis()
        rest = rig.pose_points(basis, *rig.zeros(1))[0].cpu().numpy()
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    texture = uvs = None
    if g.texture is not None and g.uvs is not None:
        tex = torch.as_tensor(np.array(g.texture), dtype=torch.float32, device=dev).permute(2, 0, 1)[None] / 255
        if max(tex.shape[-2:]) > 512:
            tex = torch.nn.functional.interpolate(tex, size=(512, 512), mode="area")
        texture = tex[0].permute(1, 2, 0).contiguous()
        uvs = torch.as_tensor(np.array(g.uvs), dtype=torch.float32, device=dev)
    coords = rest_coordinates(rest)
    return Character(Path(path), g, rig, rest, coords, basis, texture, uvs,
                     torch.as_tensor(coords, dtype=torch.float32, device=dev))


def characters(folder: Path, device: str = "cpu", log=print) -> list[Character]:
    """Every skinned .glb under ``folder`` that loads."""
    out = []
    for path in sorted(Path(folder).rglob("*.glb")):
        try:
            out.append(load_character(path, device))
        except Exception as e:  # not skinned, or a layout the loader does not read
            log(f"[learn] skipping {path.name}: {type(e).__name__}: {e}")
    return out


def procedural_motion(rig: RigModel, frames: int, rng: np.random.Generator, fps: float = 24.0,
                      amplitude: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth random motion of every joint: per joint and axis, a sum of three slow waves (0.15 to 1.5 Hz),
    scaled up with the joint's depth in the skeleton so limbs swing more than the spine, eased in from rest."""
    depth = np.zeros(rig.n_joints)
    for j in rig.order:
        p = rig.parent[j]
        depth[j] = 0 if p < 0 else depth[p] + 1
    reach = 0.35 + 0.65 * depth / max(1.0, depth.max())
    t = np.arange(frames) / fps
    rot = np.zeros((frames, rig.n_joints, 3))
    for _ in range(3):
        freq = rng.uniform(0.15, 1.5, (rig.n_joints, 3))
        phase = rng.uniform(0, 2 * np.pi, (rig.n_joints, 3))
        size = rng.uniform(0.0, 1.0, (rig.n_joints, 3)) ** 2
        rot += np.sin(2 * np.pi * freq[None] * t[:, None, None] + phase[None]) * size[None]
    rot *= amplitude / math.sqrt(3) * reach[None, :, None]
    ease = np.clip(t / 0.5, 0, 1)[:, None, None]
    rot = rot * ease
    tr = np.zeros((frames, 3))
    tr[:, 1] = 0.03 * rig.size * np.sin(2 * np.pi * rng.uniform(0.3, 1.2) * t) * ease[:, 0, 0]
    return (torch.as_tensor(rot, dtype=rig.dtype, device=rig.device),
            torch.as_tensor(tr, dtype=rig.dtype, device=rig.device))


def random_pose(char: Character, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """One pose: from the character's own animations at a random time (when it has any, half the time), or
    from procedural motion."""
    g, rig = char.glb, char.rig
    if g.animations and rng.random() < 0.5:
        anim = int(rng.integers(len(g.animations)))
        rot, tr = from_animation(rig, g, anim, [rng.uniform(0, g.duration(anim))])
        return rot, tr
    rot, tr = procedural_motion(rig, 48, rng, amplitude=rng.uniform(0.8, 2.2))
    k = int(rng.integers(12, 48))
    return rot[k:k + 1], tr[k:k + 1]


def procedural_texture(rng: np.random.Generator, size: int = 256) -> np.ndarray:
    """Colour patches with multi-scale noise: (size, size, 3) uint8."""
    img = np.zeros((size, size, 3))
    for scale in (4, 16, 64):
        coarse = rng.random((scale, scale, 3))
        img += np.kron(coarse, np.ones((size // scale, size // scale, 1)))[:size, :size] / scale ** 0.3
    img = (img - img.min()) / (np.ptp(img) or 1.0)
    base = rng.random(3)
    img = 0.55 * base + 0.45 * img
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def noise_colours(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Per-vertex colours from random waves over the rest pose: a texture for meshes without one."""
    p = (points - points.min(0)) / (np.ptp(points, 0).max() or 1.0)
    out = np.full((len(p), 3), rng.random(3) * 0.6 + 0.2)
    for _ in range(6):
        k = rng.normal(0, 12, 3)
        out += rng.normal(0, 0.15, 3)[None] * np.sin(p @ k + rng.uniform(0, 2 * np.pi))[:, None]
    return np.clip(out, 0, 1)


@dataclass
class Look:
    texture: np.ndarray | None
    colours: np.ndarray | None
    light: list | None
    background: tuple


def random_look(char: Character, rng: np.random.Generator) -> Look:
    texture, colours = None, None
    if char.texture is not None and rng.random() < 0.6:
        gain = torch.as_tensor(rng.uniform(0.7, 1.3, 3), dtype=torch.float32, device=char.texture.device)
        bias = torch.as_tensor(rng.uniform(-0.1, 0.1, 3), dtype=torch.float32, device=char.texture.device)
        texture = (char.texture * gain + bias).clamp(0, 1) * 255
    elif char.uvs is not None and rng.random() < 0.5:
        texture = procedural_texture(rng)
    else:
        colours = noise_colours(char.rest, rng)
    light = None
    if rng.random() < 0.7:
        light = (rng.normal(0, 1, 3) + np.array([0, 1.2, 0])).tolist()
    grey = 1.0 - rng.uniform(0, 0.08)
    return Look(texture, colours, light, (grey, grey, grey))


def render(char: Character, vertices: np.ndarray, cam: Camera, look: Look):
    """Colour image (H, W, 3) in [0, 1], surface coordinates (H, W, 3) and mask (H, W) of posed vertices."""
    rgb, mask = render_mesh(vertices, char.faces, cam, char.uvs if look.texture is not None else None,
                            look.texture, vertex_colors=look.colours, background=look.background,
                            shade=look.light is None, light=look.light)
    coords, _ = render_mesh(vertices, char.faces, cam, vertex_colors=char.gpu_coords, background=(0, 0, 0),
                            shade=False)
    return rgb.numpy(), coords.numpy(), mask.numpy() > 0.5


def degrade(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Video-like wear: a little blur, noise and a colour shift."""
    from scipy.ndimage import gaussian_filter

    out = rgb
    if rng.random() < 0.5:
        out = gaussian_filter(out, sigma=(rng.uniform(0.3, 1.2), rng.uniform(0.3, 1.2), 0))
    out = out * rng.uniform(0.92, 1.08, 3)[None, None] + rng.normal(0, rng.uniform(0, 0.02), out.shape)
    return np.clip(out, 0, 1)


def sample(char: Character, rng: np.random.Generator, size: int = 256) -> dict:
    """One training pair: the start frame (rest pose) and a moving frame from the same camera, with their
    surface coordinates and masks. Arrays are float32 (H, W, C) / bool (H, W)."""
    rig = char.rig
    rot, tr = random_pose(char, rng)
    with torch.no_grad():
        posed = rig.pose_points(char.basis, rot, tr)[0].cpu().numpy()
    stretch = rng.uniform(0.8, 1.25, 3)
    rest = char.rest * stretch
    posed = posed * stretch
    cam = start_camera(rest, size, size, yaw_deg=rng.uniform(-180, 180), elevation_deg=rng.uniform(0, 25),
                       fill=rng.uniform(0.45, 0.75))
    look = random_look(char, rng)
    start_rgb, start_coords, start_mask = render(char, rest, cam, look)
    frame_cam = cam
    if rng.random() < 0.3:  # the video's camera drifting a little
        shift = torch.tensor(rng.normal(0, 0.01 * char.rig.size, 3), dtype=torch.float32)
        view = cam.view.clone()
        view[:3, 3] += shift
        frame_cam = Camera(view, cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height)
    frame_rgb, frame_coords, frame_mask = render(char, posed, frame_cam, look)
    return {"start_rgb": start_rgb.astype(np.float32), "start_coords": start_coords.astype(np.float32),
            "start_mask": start_mask, "frame_rgb": degrade(frame_rgb, rng).astype(np.float32),
            "frame_coords": frame_coords.astype(np.float32), "frame_mask": frame_mask}


def batch(chars: list[Character], rng: np.random.Generator, n: int, size: int = 256) -> dict:
    """``n`` samples from random characters, stacked as (n, C, H, W) float tensors (masks (n, 1, H, W))."""
    items = [sample(chars[int(rng.integers(len(chars)))], rng, size) for _ in range(n)]
    out = {}
    for key in items[0]:
        a = np.stack([it[key] for it in items])
        out[key] = torch.as_tensor(a[..., None] if a.ndim == 3 else a).permute(0, 3, 1, 2).float()
    return out
