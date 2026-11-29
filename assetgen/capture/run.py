"""One clip from one motion prompt: start frame, video, tracks, fit, timing, glTF.

    <folder>/
      start.png, start_mask.png, camera.json, seeds.npz    the start frame and its seeds (the character's)
      <clip>.webm                                          the generated video
      <clip>_tracks.npz                                    tracks, certainty, sampled depth
      <clip>_motion.npz                                    the fitted motion, before looping
      <clip>.glb                                           the asset with the clip
      <clip>.wav                                           its sound, when the video has one
      <clip>.json                                          what was measured

Everything a clip makes is named after it, so several clips of one character can share a folder.

With several cameras (``VideoSpec.views``), each has its own start frame, camera and seeds under
``views/<angle>/``. In the "panels" layout one video shows them side by side, starting from
``start_<angles>.png``, the panels put together: one generation, so one performance seen from every angle.
In the "clips" layout each camera gets a video of its own (``<clip>_<angle>.webm``), and the clips, separate
performances, are lined up in time (:mod:`assetgen.capture.align`). Either way, every camera's tracks pull
on one skeleton (:func:`assetgen.capture.fit.fit_views`), so what one camera cannot see, a limb swung
towards or away from it, another sees across its picture.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..animate import clip_name, split_prompt
from ..gltf_anim import AnimatedGLB
from . import clip as clip_
from . import motion as motion_
from .camera import render_start, seed_points, start_camera, write_start
from .fit import FitOptions, View, fit_views
from .rig import RigModel
from .align import align_views
from .silhouette import Silhouette, masks, overlap
from .video import (DEFAULT_RECIPE, DEFAULT_VIEWS, FPS, VideoSpec, angles, generate, label, parse_views, read_audio,
                    read_frames, video_prompt, write_audio)

# Mean RGB difference over the character between a video's first frame and the start frame. Videos made from
# the start frame by MiniMax-H3's first/last-frame mode measured 0.04 to 0.05 (compression); one from its
# reference mode, which draws its own first frame, 0.33.
START_MATCH = 0.15
LOOP_SECONDS = 4.2      # a loop's video: 107 frames, room for the ease out of rest, cycles, the ease back
ONCE_SECONDS = 2.2      # 56 frames


def view_folder(folder: Path, yaw: float, yaws) -> Path:
    """Where a camera's start frame, camera and seeds go: the folder itself for one camera."""
    return Path(folder) if len(yaws) == 1 else Path(folder) / "views" / label(yaw)


def prepare_views(asset: Path, folder: Path, spec: VideoSpec, points: int = 1500, device: str = "cpu"):
    """The start frame of ``asset`` at rest from each of ``spec``'s cameras, with its camera and seeds, written
    to :func:`view_folder`. Returns the asset, its rig and, per camera, (camera, seeds, folder)."""
    g = AnimatedGLB(asset)
    rig = RigModel(g, device=device)
    with torch.no_grad():
        rest = rig.pose_points(rig.vertex_basis(), *rig.zeros(1))[0].cpu().numpy()
    yaws = spec.yaws()
    out = []
    for yaw in yaws:
        yaw_deg, elevation_deg = angles(yaw)
        cam = start_camera(rest, spec.width, spec.height, yaw_deg=yaw_deg, elevation_deg=elevation_deg)
        rgb, mask, face, bary = render_start(rest, rig.faces, cam, g.uvs, g.texture)
        seeds = seed_points(mask, face, bary, points, rgb=rgb)
        where = view_folder(folder, yaw, yaws)
        write_start(where, rgb, cam, seeds, mask)
        out.append((cam, seeds, where))
    return g, rig, out


def prepare(asset: Path, folder: Path, spec: VideoSpec, points: int = 1500, device: str = "cpu"):
    """The start frame of ``asset`` at rest, its camera and seeds, written to ``folder`` (one camera)."""
    from dataclasses import replace

    g, rig, [(cam, seeds, _)] = prepare_views(asset, folder, replace(spec, views=()), points, device)
    return g, rig, cam, seeds


DIVIDER = 2           # pixels either side of a panel boundary drawn as a split-screen divider
DIVIDER_GREY = 200


def panels_start(folder: Path, view_folders: list[Path], yaws) -> Path:
    """The cameras' start frames side by side, with a thin grey divider between them, so the video model
    reads them as a split screen of one character rather than several characters: the start frame of a
    split-screen video."""
    from PIL import Image

    images = [Image.open(f / "start.png").convert("RGB") for f in view_folders]
    sheet = Image.new("RGB", (sum(i.width for i in images), images[0].height), (255, 255, 255))
    x = 0
    for image in images:
        sheet.paste(image, (x, 0))
        x += image.width
    pixels = np.array(sheet)
    for k in range(1, len(images)):
        edge = k * images[0].width
        pixels[:, edge - DIVIDER:edge + DIVIDER] = DIVIDER_GREY
    sheet = Image.fromarray(pixels)
    path = Path(folder) / f"start_{'_'.join(label(y) for y in yaws)}.png"
    sheet.save(path)
    return path


def start_difference(frame: np.ndarray, folder: Path) -> float:
    """How far a video frame is from the start frame in ``folder``, over the character (mean RGB in [0, 1])."""
    from PIL import Image

    start = np.asarray(Image.open(folder / "start.png").convert("RGB"), dtype=np.float32) / 255
    mask = np.asarray(Image.open(folder / "start_mask.png")) > 127
    return float(np.abs(frame.astype(np.float32) / 255 - start).mean(-1)[mask].mean())


def capture(asset: Path, prompt: str, folder: Path, spec: VideoSpec, subject: str | None = None, seed: int = 0,
            video: Path | list[Path] | None = None, device: str = "cuda", depth: bool = False,
            opts: FitOptions | None = None, tracker: str | None = None, corr_model=None, init_model=None,
            log=print) -> dict:
    """Make (or take) a video for ``prompt`` and fit it onto ``asset``'s rig. Returns the clip's entry for
    clips.json: ``glb``, ``prompt``, ``loop``, ``loop_frames``, ``fps``, ``source``, ``events``,
    ``phases`` (one-shots) and ``sound`` when there is one.

    With several cameras, ``video`` is the split-screen video ("panels") or one video per camera ("clips").
    ``tracker``: "cotracker" (default, or ASSETGEN_TRACKER) or "corr", the correspondence model at
    ``corr_model`` (or ASSETGEN_CORR_MODEL)."""
    import os

    tracker = tracker or os.environ.get("ASSETGEN_TRACKER", "cotracker")
    corr_model = corr_model or os.environ.get("ASSETGEN_CORR_MODEL")
    init_model = init_model or os.environ.get("ASSETGEN_INIT_MODEL")
    from dataclasses import replace

    from . import track

    text, loops = split_prompt(prompt)
    name = clip_name(text)
    folder = Path(folder)
    dev = device if device != "cuda" or torch.cuda.is_available() else "cpu"
    yaws = spec.yaws()
    panels = len(yaws) > 1 and spec.layout == "panels"
    g, rig, cams = prepare_views(asset, folder, spec, device=dev)
    w, h = spec.width, spec.height
    log(f"[capture] {text!r}: {len(yaws)} camera{'s' if len(yaws) > 1 else ''} at "
        f"{', '.join(label(y) for y in yaws)} degrees, {w}x{h} each"
        + (", side by side in one video" if panels else ", a video each" if len(yaws) > 1 else ""))

    seconds = LOOP_SECONDS if loops else ONCE_SECONDS
    videos = [video] if isinstance(video, (str, Path)) else list(video or [])
    view_frames, fps = [], None
    if len(yaws) == 1 or panels:
        start = cams[0][2] / "start.png" if len(yaws) == 1 else panels_start(folder, [c[2] for c in cams], yaws)
        if not videos:
            videos = [generate(video_prompt(text, subject, len(yaws)), start, start, seconds,
                               replace(spec, width=w * len(yaws)), seed, folder / f"{name}.webm", log)]
        frames, fps = read_frames(videos[0], w * len(yaws), h)
        view_frames = [frames[:, :, k * w:(k + 1) * w].copy() for k in range(len(yaws))]
        if len(yaws) > 1:
            for panel in view_frames:  # the divider is not the character: give it back to the background
                panel[:, :, :DIVIDER + 2] = panel[:, :, DIVIDER + 2:DIVIDER + 6].mean(axis=2, keepdims=True)
                panel[:, :, -DIVIDER - 2:] = panel[:, :, -DIVIDER - 6:-DIVIDER - 2].mean(axis=2, keepdims=True)
    else:
        if not videos:
            for k, (_, _, where) in enumerate(cams):
                start = where / "start.png"
                videos.append(generate(video_prompt(text, subject), start, start, seconds, spec, seed + 1000 * k,
                                       folder / f"{name}_{label(yaws[k])}.webm", log))
        if len(videos) != len(yaws):
            raise ValueError(f"{len(yaws)} cameras need {len(yaws)} videos, one each (got {len(videos)})")
        for v in videos:
            frames, rate = read_frames(v, w, h)
            view_frames.append(frames)
            fps = fps or rate
    if abs(fps - FPS) > 0.5:
        log(f"[capture] note: the video runs at {fps:g} fps")

    ends_on_start = True
    for k, ((_, _, where), frames) in enumerate(zip(cams, view_frames)):
        first, last = start_difference(frames[0], where), start_difference(frames[-1], where)
        which = f"camera {label(yaws[k])}'s {'panel' if panels else 'video'}" if len(yaws) > 1 else str(videos[0])
        if first > START_MATCH:
            raise ValueError(
                f"{which} does not start on the start frame (its first frame differs by {first:.2f} on the "
                f"character; one made from it differs by under {START_MATCH}). Every tracked point is a known "
                f"point on the mesh only because the video starts on {where / 'start.png'}: make it with a "
                f"first-frame mode (MiniMax-H3 FL2VA or I2VA), not from references (Ref2VA).")
        if last > START_MATCH:
            ends_on_start = False
            log(f"[capture] {which} does not end on the start frame (differs by {last:.2f}); its end is left free")

    views, saved = [], {}
    for k, ((cam, seeds, where), frames) in enumerate(zip(cams, view_frames)):
        if tracker == "corr":
            from PIL import Image

            start_rgb = np.asarray(Image.open(where / "start.png").convert("RGB"), dtype=np.float32) / 255
            start_mask = np.asarray(Image.open(where / "start_mask.png")) > 127
        else:
            start_rgb = start_mask = None
        tracks, visible = track.track_with(tracker, frames, seeds, rig, cam, start_rgb, start_mask, dev, corr_model,
                                           log)
        observed = None
        if depth:
            from . import depth as depth_

            observed = depth_.sample(depth_.estimate(frames, device=dev, log=log), tracks)
        views.append(View(cam, seeds, tracks, visible, observed,
                          Silhouette(masks(frames), device=rig.device, dtype=rig.dtype)))
        suffix = "" if len(yaws) == 1 else f"_{k}"
        saved.update({f"tracks{suffix}": tracks, f"visible{suffix}": visible,
                      **({f"depth{suffix}": observed} if observed is not None else {})})
    np.savez(folder / f"{name}_tracks.npz", **saved)
    report = {}
    if len(yaws) > 1 and not panels:
        views, maps = align_views(rig, views, opts, log=log)
        report["alignment"] = [[round(float(x), 2) for x in m] for m in maps[1:]]

    opts = opts or FitOptions(anchor_end=ends_on_start)
    start_motion = None
    if init_model:
        from ..learn import init as init_

        start_motion = init_.predict(init_.load(init_model, dev), rig, views)
        log("[capture] starting the fit from the motion initialiser's prediction")
    result = fit_views(rig, views, opts, log=log, start=start_motion)
    if len(views) > 1:
        misses = [v["residual_px"]["mean"] for v in result.report["views"]]
        if max(misses) > 3 * max(min(misses), 0.3):
            worst = int(np.argmax(misses))
            log(f"[capture] camera {label(yaws[worst])} disagrees with the others (its tracks miss the fit by "
                f"{misses[worst]:.1f} px against {min(misses):.1f} px): its "
                f"{'panel shows a different motion' if panels else 'clip is a different performance'}")
        for k, v in enumerate(result.report["views"]):
            if v.get("dropped_by_bone"):
                log(f"[capture] camera {label(yaws[k])} was overruled on "
                    + ", ".join(f"{b} ({share:.0%})" for b, share in list(v["dropped_by_bone"].items())[:4]))
    m = motion_.Motion(result.rotation, result.translation, result.travel)
    report["outline"] = [overlap(rig, result.rotation, result.translation, v.cam, masks(f))
                         for v, f in zip(views, view_frames)] if len(yaws) == 1 or panels else         [overlap(rig, result.rotation, result.translation, views[0].cam, masks(view_frames[0]))]
    report["motion_stats"] = motion_.stats(rig, m, fps)
    np.savez(folder / f"{name}_motion.npz", rotation=m.rotation.cpu().numpy(), translation=m.translation.cpu().numpy(),
             travel=m.travel.cpu().numpy())
    frames = view_frames[0]
    video = videos[0]

    audio = read_audio(video)
    sound_onsets = motion_.onsets(audio, 32000) if audio is not None else []
    entry = {"prompt": text, "loop": loops, "fps": fps, "source": "video", "video": str(video)}
    report.update({"fit": result.report, "frames": len(frames), "views": list(yaws),
                   "layout": spec.layout if len(yaws) > 1 else None})
    if loops:
        m, cut = motion_.loop(rig, m, fps, skip_end=0.5 if opts.anchor_end else 0.0)
        entry["loop_frames"] = cut["frames"]
        report["loop"] = cut
        log(f"[capture] loop: {cut['frames']} frames ({cut['seconds']:.2f} s) from frame {cut['start']}, "
            f"seam {cut['seam']:.3f}")
        if audio is not None:
            a = int(cut["start"] / fps * 32000)
            audio = audio[a:a + int(cut["frames"] / fps * 32000)]
            sound_onsets = [round(o - cut["start"] / fps, 4) for o in sound_onsets
                            if 0 <= o - cut["start"] / fps < cut["seconds"]]
    else:
        entry["loop_frames"] = None
        entry["phases"] = report["phases"] = motion_.phases(rig, m, fps, sound_onsets[:8])
        log(f"[capture] phases: active {entry['phases']['active']} s, impact at {entry['phases']['impact']} s")
    found = motion_.contacts(rig, m, fps)
    events = motion_.footsteps(found)
    if "phases" in entry:
        events.append({"time": entry["phases"]["impact"], "type": "impact"})
    entry["events"] = sorted(events, key=lambda e: e["time"])
    report["contacts"] = found
    report["travel_speed"] = float(np.linalg.norm(m.travel.mean(0).cpu().numpy()) * fps)
    if audio is not None and len(audio):
        entry["sound"] = str(write_audio(folder / f"{name}.wav", audio))
        report["onsets"] = sound_onsets[:16]

    glb = clip_.write(asset, rig, m, fps, folder / f"{name}.glb", name=name,
                      extras={k: entry[k] for k in ("prompt", "loop", "fps", "source")})
    entry["glb"] = str(glb)
    from ..learn.score import load_model, score

    report["score"] = score({**report, "entry": entry}, load_model())
    log(f"[capture] score {report['score']['score']:.2f}"
        + (": " + "; ".join(report["score"]["reasons"]) if report["score"]["reasons"] else ""))
    (folder / f"{name}.json").write_text(json.dumps({**report, "entry": entry}, indent=2, default=float))
    return entry


def capture_best(asset: Path, prompt: str, folder: Path, spec: VideoSpec, subject: str | None = None,
                 seed: int = 0, video=None, log=print, **kwargs) -> dict:
    """:func:`capture` ``spec.candidates`` times from different seeds, each under ``candidates/<seed>/``, and the
    clip that scores best (:mod:`assetgen.learn.score`) copied into ``folder``. A given ``video`` is captured
    once."""
    import shutil

    if spec.candidates <= 1 or video is not None:
        return capture(asset, prompt, folder, spec, subject, seed, video=video, log=log, **kwargs)
    text, _ = split_prompt(prompt)
    name = clip_name(text)
    tried = []
    for k in range(spec.candidates):
        where = Path(folder) / "candidates" / str(seed + k)
        log(f"[capture] candidate {k + 1} of {spec.candidates} (seed {seed + k})")
        try:
            entry = capture(asset, prompt, where, spec, subject, seed + k, log=log, **kwargs)
        except ValueError as e:  # a video that does not start on the start frame, say: try the next seed
            log(f"[capture] candidate {k + 1} failed: {e}")
            continue
        value = json.loads((where / f"{name}.json").read_text())["score"]["score"]
        tried.append((value, where, entry))
    if not tried:
        raise RuntimeError(f"none of {spec.candidates} candidates for {text!r} could be captured")
    value, best, entry = max(tried, key=lambda t: t[0])
    log(f"[capture] kept seed {best.name} (score {value:.2f}; the others "
        + ", ".join(f"{v:.2f}" for v, w, _ in tried if w != best) + ")")
    shutil.copytree(best, folder, dirs_exist_ok=True)
    moved = json.loads(json.dumps(entry).replace(json.dumps(str(best))[1:-1], json.dumps(str(folder))[1:-1]))
    record = json.loads((Path(folder) / f"{name}.json").read_text())
    record["entry"], record["candidates"] = moved, [{"seed": int(w.name), "score": v} for v, w, _ in tried]
    (Path(folder) / f"{name}.json").write_text(json.dumps(record, indent=2, default=float))
    return moved


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Motion from video: one clip from a motion prompt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="render the start frame (and its seeds) to make a video from elsewhere")
    s.add_argument("--asset", required=True, help="the rigged asset (2_rig/rigged.glb, or 3_motion/asset/<name>.glb)")
    s.add_argument("--out", required=True)
    s.add_argument("--size", default="640x640")
    s.add_argument("--view_yaw", type=float, default=None,
                   help="one camera, this many degrees round from the character's front (90: side on)")
    s.add_argument("--views", default=None, help="several cameras, degrees round from the character's front, e.g. 35,-55: every camera's tracks pull on one skeleton, so limbs swung towards one camera are seen side on by another")
    c = sub.add_parser("clip", help="generate (or take) a video and fit it onto the rig")
    c.add_argument("--asset", required=True)
    c.add_argument("--prompt", required=True, help='"An object jumps in place. [once]"; loops unless [once]')
    c.add_argument("--out", required=True)
    c.add_argument("--subject", default=None, help="what the character is, for the video prompt")
    c.add_argument("--video", nargs="+", default=None,
                   help="use this video (made from the start frame) instead of generating; with several cameras, "
                        "the split-screen video, or one per camera in the clips layout")
    c.add_argument("--video_backend", default=None, choices=["sdcpp", "command"])
    c.add_argument("--video_url", default=None)
    c.add_argument("--video_model", default=None, help=f"sdcpp recipe (default {DEFAULT_RECIPE})")
    c.add_argument("--video_command", default=None)
    c.add_argument("--video_steps", type=int, default=None)
    c.add_argument("--size", default="640x640")
    c.add_argument("--view_yaw", type=float, default=None,
                   help="one camera, this many degrees round from the character's front (default: two cameras at "
                        f"{', '.join(f'{v:g}' for v in DEFAULT_VIEWS)}; see --views)")
    c.add_argument("--views", default=None, help="several cameras, degrees round from the character's front, e.g. 35,-55: every camera's tracks pull on one skeleton, so limbs swung towards one camera are seen side on by another")
    c.add_argument("--layout", choices=["panels", "clips"], default=None, help="several cameras: panels side by side in one video (one performance), or separate clips")
    c.add_argument("--tracker", choices=["cotracker", "corr"], default=None,
                   help="how points are followed: CoTracker3 (default), or the correspondence model (--corr_model)")
    c.add_argument("--corr_model", default=None, help="the surface correspondence model (assetgen learn corr-train)")
    c.add_argument("--init_model", default=None,
                   help="start the fit from the motion initialiser's prediction (assetgen learn init-train)")
    c.add_argument("--candidates", type=int, default=None,
                   help="make this many videos from different seeds and keep the best-scoring clip")
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--device", default="cuda")
    c.add_argument("--depth", action="store_true",
                   help="also fit to Depth Anything's relative depth of the frames (made the benchmark worse)")
    a = ap.parse_args(argv)
    w, h = (int(v) for v in a.size.lower().split("x"))
    if a.cmd == "start":
        spec = VideoSpec.from_env(width=w, height=h, view_yaw=a.view_yaw, views=parse_views(a.views) or None)
        _, _, cams = prepare_views(Path(a.asset), Path(a.out), spec)
        if len(cams) == 1:
            start = cams[0][2] / "start.png"
        else:
            start = panels_start(Path(a.out), [c[2] for c in cams], spec.yaws())
        print(f"[capture] start frame {start}; make a video that starts and ends on it, at {FPS} fps, then: "
              f"assetgen capture clip --video <file> ...")
        return
    spec = VideoSpec.from_env(backend=a.video_backend, url=a.video_url, model=a.video_model,
                              command=a.video_command, steps=a.video_steps, width=w, height=h,
                              view_yaw=a.view_yaw, views=parse_views(a.views) or None, layout=a.layout,
                              candidates=a.candidates)
    entry = capture_best(Path(a.asset), a.prompt, Path(a.out), spec, a.subject, a.seed,
                    [Path(v) for v in a.video] if a.video else None, a.device, depth=a.depth, tracker=a.tracker,
                    corr_model=a.corr_model, init_model=a.init_model)
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
