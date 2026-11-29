"""Motion from video (assetgen.capture), on a small creature whose true motion is known."""
import base64
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch

from assetgen import animate, character, export
from assetgen.capture import bench, clip, motion, track
from assetgen.capture import run as capture_run
from assetgen.capture.camera import project, render_start, seed_points, start_camera
from assetgen.capture.fit import FitOptions, fit
from assetgen.capture.rig import (RigModel, axis_angle_to_matrix, from_animation, matrix_to_axis_angle,
                                  matrix_to_quaternion, quaternion_to_matrix)
from assetgen.capture.video import VideoSpec, h3_frames, video_prompt
from assetgen.finalize import ground, merge_clips
from assetgen.gltf import Rig, write_rigged_glb
from assetgen.gltf_anim import AnimatedGLB
from assetgen.mesh import TexturedMesh
from tests.test_character import add_travel_clip
from tests.test_gltf import column_asset
from tests.test_imagegen import StubImageServer, StubSdServer, catalog_files


def box(lo, hi):
    """Vertices and faces of an axis-aligned box, outward-facing."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def creature(path: Path) -> Path:
    """A body on two legs with an arm, each part rigid on its own bone; the body's joint (the hub) branches.
    Textured with noise, so every part of it is something to track."""
    parts = [((-0.3, 0.5, -0.15), (0.3, 0.9, 0.15), 0),     # body -> hub
             ((-0.25, 0.0, -0.08), (-0.1, 0.5, 0.08), 1),    # left leg
             ((0.1, 0.0, -0.08), (0.25, 0.5, 0.08), 2),      # right leg
             ((0.3, 0.75, -0.06), (0.75, 0.85, 0.06), 3)]    # arm
    verts, faces, owner = [], [], []
    for lo, hi, j in parts:
        v, f = box(lo, hi)
        faces.append(f + sum(len(x) for x in verts))
        verts.append(v)
        owner += [j] * len(v)
    v = np.concatenate(verts).astype(np.float32)
    f = np.concatenate(faces).astype(np.int32)
    weights = np.zeros((len(v), 4), np.float32)
    weights[np.arange(len(v)), owner] = 1
    rng = np.random.default_rng(0)
    uv = rng.random((len(v), 2)).astype(np.float32)
    texture = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    rig = Rig(np.array([[0, 0.5, 0], [-0.17, 0.5, 0], [0.17, 0.5, 0], [0.3, 0.8, 0]], np.float32),
              np.array([-1, 0, 0, 0]), ["hips", "leg_l", "leg_r", "arm"], weights)
    write_rigged_glb(TexturedMesh(v, f, uv, texture), rig, path)
    return path


def swing(rig: RigModel, frames: int, period: float = 16.0, travel: float = 0.0):
    """Legs swinging opposite each other about x, the arm waving about z; the hub moves by ``travel`` a frame."""
    t = torch.arange(frames, dtype=torch.float32)
    rot, tr = rig.zeros(frames)
    ramp = torch.clamp(t / 6, max=1)
    phase = torch.sin(2 * np.pi * t / period) * ramp
    j = {n: i for i, n in enumerate(rig.names)}
    rot[:, j["leg_l"], 0] = 0.5 * phase
    rot[:, j["leg_r"], 0] = -0.5 * phase
    rot[:, j["arm"], 2] = 0.6 * phase
    tr[:, 2] = travel * t
    return rot, tr


@pytest.fixture
def creature_glb(tmp_path):
    return creature(tmp_path / "creature.glb")


def test_rotation_conversions_round_trip():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(50, 3))
    w *= (rng.random((50, 1)) * 3.0) / np.linalg.norm(w, axis=1, keepdims=True)  # angles below pi: unique
    R = axis_angle_to_matrix(torch.as_tensor(w)).numpy()
    assert np.allclose(matrix_to_axis_angle(R), w, atol=1e-6)
    assert np.allclose(quaternion_to_matrix(matrix_to_quaternion(R)), R, atol=1e-9)
    assert np.allclose(axis_angle_to_matrix(torch.zeros(3, dtype=torch.float64)).numpy(), np.eye(3))


def test_rig_model_is_the_gltf_skin(tmp_path):
    mesh, rig = column_asset()
    path = tmp_path / "c.glb"
    write_rigged_glb(mesh, rig, path)
    add_travel_clip(path, 0.4, lift=0.1)
    g = AnimatedGLB(path)
    model = RigModel(g, dtype=torch.float64)
    times = np.linspace(0, 1, 7)
    posed = model.pose_points(model.vertex_basis(), *from_animation(model, g, 0, times)).numpy()
    assert np.abs(posed - np.stack([g.posed(0, t) for t in times])).max() < 1e-6
    assert model.names[model.hub] == "root"


def test_hub_is_where_the_skeleton_branches(creature_glb):
    assert RigModel(AnimatedGLB(creature_glb)).names[0] == "hips"
    rig = RigModel(AnimatedGLB(creature_glb))
    assert rig.names[rig.hub] == "hips"


def _scene(glb, size=192):
    g = AnimatedGLB(glb)
    rig = RigModel(g)
    with torch.no_grad():
        rest = rig.pose_points(rig.vertex_basis(), *rig.zeros(1))[0].numpy()
    cam = start_camera(rest, size, size)
    rgb, mask, face, bary = render_start(rest, rig.faces, cam, g.uvs, g.texture)
    return g, rig, cam, seed_points(mask, face, bary, 400, inset=1)


def test_seeds_lie_on_the_character(creature_glb):
    g, rig, cam, seeds = _scene(creature_glb)
    assert len(seeds.pixels) > 100
    assert np.allclose(seeds.bary.sum(1), 1, atol=1e-4) and (seeds.bary >= -1e-4).all()
    tracks, visible = track.exact(rig, *rig.zeros(1), seeds, cam)
    assert np.abs(tracks[0] - seeds.pixels).max() < 0.75   # a seed projects back onto its own pixel
    assert visible.mean() > 0.95


def test_fit_recovers_a_known_motion_from_its_tracks(creature_glb):
    g, rig, cam, seeds = _scene(creature_glb)
    truth = swing(rig, 24)
    tracks, visible = track.exact(rig, *truth, seeds, cam)
    result = fit(rig, seeds, tracks, visible, cam, FitOptions(iterations=250, refine=60), log=lambda *_: None)
    s = bench.score(rig, (result.rotation, result.translation), truth, cam)
    assert result.report["residual_px"]["mean"] < 1.0
    assert s["fit"]["vertex_mean"] < 0.5 * s["rest"]["vertex_mean"]
    assert s["fit"]["across_view"] < 0.01


def test_loop_takes_one_cycle_and_closes_it(creature_glb):
    rig = RigModel(AnimatedGLB(creature_glb))
    rot, tr = swing(rig, 90, period=20.0, travel=0.01)
    looped, cut = motion.loop(rig, motion.Motion(rot, tr, torch.zeros(90, 2)), fps=24, skip=0.3)
    assert cut["frames"] in (20, 40) and cut["seam"] < 0.05
    assert torch.allclose(looped.rotation[0], looped.rotation[-1], atol=1e-6)
    assert torch.allclose(looped.translation[0], looped.translation[-1], atol=1e-6)
    # the hub's 0.01 a frame along z is ground covered: it becomes travel, not a jump at the seam
    assert np.isclose(float(looped.travel[0, 1]), 0.01, atol=1e-4)


def test_contacts_and_footsteps(creature_glb):
    rig = RigModel(AnimatedGLB(creature_glb))
    rot, tr = swing(rig, 48, period=24.0)
    found = motion.contacts(rig, motion.Motion(rot, tr, torch.zeros(48, 2)), fps=24)
    assert {c["joint"] for c in found} <= {"leg_l", "leg_r", "hips"} and found
    steps = motion.footsteps(found)
    assert all(e["type"] == "contact" for e in steps) and steps == sorted(steps, key=lambda e: e["time"])
    assert all(e["time"] > 0 for e in steps)


def test_standing_still_takes_no_steps(creature_glb):
    rig = RigModel(AnimatedGLB(creature_glb))
    rot, tr = rig.zeros(48)
    rot[:, 3, 2] = torch.sin(torch.arange(48) / 6.0)          # only the arm moves; the feet stay planted
    found = motion.contacts(rig, motion.Motion(rot, tr, torch.zeros(48, 2)), fps=24)
    assert found and all(c["start"] == 0 for c in found)
    assert motion.footsteps(found) == []


def test_phases_of_a_one_shot_and_sound_onsets(creature_glb):
    rig = RigModel(AnimatedGLB(creature_glb))
    T = 48
    rot, tr = rig.zeros(T)
    swing_up = torch.clamp((torch.arange(T) - 20) / 6, 0, 1)            # still, then a fast swing, then still
    rot[:, 3, 2] = 1.2 * swing_up
    m = motion.Motion(rot, tr, torch.zeros(T, 2))
    p = motion.phases(rig, m, fps=24)
    assert 18 / 24 <= p["active"][0] <= 21 / 24 and 24 / 24 <= p["active"][1] <= 27 / 24
    assert p["active"][0] <= p["impact"] <= p["active"][1] + 1 / 24
    rate = 16000
    audio = np.random.default_rng(0).normal(0, 0.002, rate * 2)
    for at in (0.5, 1.25):
        k = int(at * rate)
        audio[k:k + 400] += np.sin(np.arange(400) * 0.6) * np.linspace(1, 0, 400)
    onsets = motion.onsets(audio, rate)
    assert any(abs(o - 0.5) < 0.03 for o in onsets[:2]) and any(abs(o - 1.25) < 0.03 for o in onsets[:2])
    assert motion.phases(rig, m, fps=24, onsets=[1.0])["impact"] == 1.0


def test_a_clip_from_video_merges_with_others_into_the_character_file(creature_glb, tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    rig = RigModel(AnimatedGLB(creature_glb))
    rot, tr = swing(rig, 24)
    m = motion.Motion(rot, tr, torch.zeros(24, 2))
    wave = tmp_path / "wave.wav"
    from assetgen.capture.video import write_audio

    write_audio(wave, np.zeros(16000, np.float32))
    first = clip.write(creature_glb, rig, m, 24, tmp_path / "a" / "walk.glb", name="walk")
    second = clip.write(creature_glb, rig, m, 24, tmp_path / "b" / "wave.glb", name="wave")
    reread = AnimatedGLB(first)
    with torch.no_grad():
        want = rig.pose_points(rig.vertex_basis(), rot[10:11], tr[10:11])[0].numpy()
    assert np.abs(reread.posed(0, 10 / 24) - want).max() < 1e-4
    clips = [{"glb": str(first), "prompt": "An object walks forward.", "loop": True, "loop_frames": 23, "fps": 24,
              "source": "video", "events": [{"time": 0.25, "type": "contact", "joint": "leg_l"}]},
             {"glb": str(second), "prompt": "An object waves.", "loop": False, "fps": 24, "source": "video",
              "phases": {"windup": [0, 0.2], "active": [0.2, 0.5], "recovery": [0.5, 0.96], "impact": 0.4},
              "events": [{"time": 0.4, "type": "impact"}], "sound": str(wave)}]
    out = tmp_path / "run" / "creature.glb"
    info = merge_clips(clips, out, log=lambda *_: None)
    info["ground_offset"] = ground(out, log=lambda *_: None)
    path = character.write(out, info)
    data = json.loads(path.read_text())
    jsonschema.validate(data, json.loads((export.ROOT / "schema" / "character.schema.json").read_text()))
    walk, wave_clip = data["clips"]
    assert walk["source"] == "video" and walk["fps"] == 24 and walk["frames"] == 24
    assert walk["events"][0]["joint"] == "leg_l"
    assert wave_clip["role"] == "action" and wave_clip["phases"]["impact"] == 0.4
    assert wave_clip["sound"] == "sounds/waves.wav" and (out.parent / "sounds" / "waves.wav").exists()
    assert "CoTracker3" in data["license"]["note"]
    exported = export.export(out, "godot", tmp_path / "exports")
    assert (exported / "sounds" / "waves.wav").exists()


def test_video_prompt_and_frame_counts():
    assert [h3_frames(s) for s in (0.1, 2.2, 4.2)] == [5, 56, 107]
    assert all((h3_frames(s) - 5) % 17 == 0 for s in np.linspace(0.2, 8, 30))
    text = video_prompt("An object jumps in place.", "a red fox")
    assert text.startswith("A red fox jumps in place.") and "static" in text


def test_video_tag_routes_a_prompt_to_capture():
    assert animate.split_prompt("An object roars. [once] [video]") == ("An object roars.", False)
    assert animate.split_prompt("An object walks forward. [video]") == ("An object walks forward.", True)
    assert animate.from_video("An object roars. [VIDEO] [once]")
    assert not animate.from_video("An object roars. [once]")


def test_pipeline_passes_video_options_only_with_video_prompts(tmp_path):
    from assetgen.pipeline import Options, stage_commands

    o = Options(out=tmp_path, image=tmp_path / "x.png", prompts=["An object walks forward."],
                video_args=["--video_url", "http://h:1"], text=None)
    assert "--video_url" not in stage_commands(o)["animate"][0]
    o.prompts.append("An object pounces. [once] [video]")
    anim = stage_commands(o)["animate"][0]
    assert anim[anim.index("--video_url") + 1] == "http://h:1"


class StubVideoServer(StubSdServer):
    """sd-server's native video API: a job that completes on the first poll."""

    def do_GET(self):
        if self.path.startswith("/sdcpp/v1/jobs/"):
            self._json({"id": "job_1", "kind": "vid_gen", "status": "completed",
                        "result": {"b64_json": base64.b64encode(b"WEBM").decode(), "mime_type": "video/webm",
                                   "output_format": "webm", "fps": 24, "frame_count": 56}})
        else:
            super().do_GET()

    def do_POST(self):
        if self.path == "/sdcpp/v1/vid_gen":
            length = int(self.headers.get("Content-Length") or 0)
            StubImageServer.requests.append((self.path, json.loads(self.rfile.read(length)), None))
            self._json({"id": "job_1", "kind": "vid_gen", "status": "queued", "poll_url": "/sdcpp/v1/jobs/job_1"},
                       202)
        else:
            super().do_POST()


H3_FILES = ["diffusion_models/minimax_h3_ref2va-Q4_K_M.gguf", "diffusion_models/minimax_h3_fl2va-Q4_K_M.gguf",
            "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "vae/minimax_h3_audio_vae_fp32.safetensors",
            "vae/minimax_h3_video_vae_fp16.safetensors"]


def test_sdcpp_video_job_selects_the_h3_files_and_unloads(tmp_path):
    from assetgen.capture.video import sdcpp_generate

    StubImageServer.requests = []
    StubSdServer.state = {"state": "empty", "recipe": None, "models": {}}
    StubSdServer.files = catalog_files(*H3_FILES)
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubVideoServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        start = tmp_path / "start.png"
        start.write_bytes(b"PNG")
        spec = VideoSpec(url=f"http://127.0.0.1:{server.server_address[1]}", steps=8)
        out = sdcpp_generate("a fox pounces", start, start, 56, spec, 3, tmp_path / "video.webm",
                             log=lambda *_: None, poll=0.01)
    finally:
        server.shutdown()
    assert out.read_bytes() == b"WEBM"
    paths = [p for p, _, _ in StubImageServer.requests]
    assert paths == ["/sdcpp/v1/models/load", "/sdcpp/v1/vid_gen", "/sdcpp/v1/models/unload"]
    loaded, body = StubImageServer.requests[0][1], StubImageServer.requests[1][1]
    assert body["init_image"] == body["end_image"] == base64.b64encode(b"PNG").decode()
    assert body["video_frames"] == 56 and body["fps"] == 24 and body["sample_params"]["sample_steps"] == 8
    assert loaded == {"recipe": "minimax-h3-fl2va", "models": {
        "diffusion_model": "diffusion_models/minimax_h3_fl2va-Q4_K_M.gguf",
        "llm": "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "vae": "vae/minimax_h3_video_vae_fp16.safetensors",
        "audio_vae": "vae/minimax_h3_audio_vae_fp32.safetensors"}}


def test_command_backend_fills_the_template(tmp_path):
    from assetgen.capture.video import command_generate

    start = tmp_path / "start.png"
    start.write_bytes(b"PNG")
    script = tmp_path / "make.py"
    script.write_text("import shutil, sys\nshutil.copy(sys.argv[1], sys.argv[2])\n"
                      "open(sys.argv[2] + '.args', 'w').write(' '.join(sys.argv[3:]))\n")
    spec = VideoSpec(backend="command", command=f'"{sys.executable}" "{script}" {{init}} {{out}} {{frames}} {{prompt}}')
    out = command_generate("a fox", start, start, 56, spec, 0, tmp_path / "v.webm", log=lambda *_: None)
    assert out.read_bytes() == b"PNG"
    assert Path(str(out) + ".args").read_text() == "56 a fox"


def test_capture_from_a_video_file_end_to_end(creature_glb, tmp_path, monkeypatch):
    """A rendered video of a known motion in, a looping clip with travel and footsteps out. Tracks are the
    exact ones (CoTracker is a download), so this checks everything around the tracker."""
    import imageio.v3 as iio

    spec = VideoSpec(width=160, height=160)
    g, rig, cam, seeds = capture_run.prepare(creature_glb, tmp_path / "start", spec)
    truth = swing(rig, 72, period=16.0)
    frames = bench.render_video(rig, *truth, cam, g.uvs, g.texture, light=False)  # starts on the start frame
    iio.imwrite(tmp_path / "given.mp4", frames, fps=24)
    exact = track.exact(rig, *truth, seeds, cam)
    calls = []
    monkeypatch.setattr(track, "cotracker", lambda *a, **k: calls.append(1) or exact)
    opts = FitOptions(iterations=200, refine=40)
    entry = capture_run.capture(creature_glb, "An object marches on the spot. [video]", tmp_path / "clip", spec,
                                video=tmp_path / "given.mp4", device="cpu", depth=False, opts=opts,
                                log=lambda *_: None)
    assert entry["source"] == "video" and entry["loop"] and entry["fps"] == 24
    assert entry["loop_frames"] in (16, 32, 48)
    assert Path(entry["glb"]).exists() and AnimatedGLB(entry["glb"]).animations == ["marches_on_the_spot"]
    assert all(e["joint"] in ("leg_l", "leg_r", "hips") for e in entry["events"] if e["type"] == "contact")
    report = json.loads((tmp_path / "clip" / "marches_on_the_spot.json").read_text())
    assert (tmp_path / "clip" / "marches_on_the_spot_tracks.npz").exists()
    assert report["fit"]["residual_px"]["mean"] < 1.0

    # Through the motion stage: made once, then reused.
    monkeypatch.setattr(capture_run, "generate", lambda *a, **k: tmp_path / "given.mp4")
    kwargs = dict(subject=None, seed=0, device="cpu", depth=False, log=lambda *_: None)
    real_capture = capture_run.capture
    monkeypatch.setattr(capture_run, "capture", lambda *a, **k: real_capture(*a, **{**k, "opts": opts}))
    first = animate.run_video(creature_glb, tmp_path / "video", ["An object marches on the spot. [video]"], spec,
                              **kwargs)
    again = animate.run_video(creature_glb, tmp_path / "video", ["An object marches on the spot. [video]"], spec,
                              **kwargs)
    assert first == again and len(calls) == 2


def test_start_camera_frames_the_silhouette(creature_glb):
    rig = RigModel(AnimatedGLB(creature_glb))
    with torch.no_grad():
        rest = rig.pose_points(rig.vertex_basis(), *rig.zeros(1))[0]
    for yaw in (35.0, 90.0):
        cam = start_camera(rest.numpy(), 320, 240, yaw_deg=yaw, fill=0.6)
        xy, _ = project(rest, cam)
        lo, hi = xy.min(0).values.numpy(), xy.max(0).values.numpy()
        span = (hi - lo) / np.array([320, 240])
        assert abs(span.max() - 0.6) < 0.02                         # fills 60% on its limiting side
        assert np.allclose((lo + hi) / 2, [160, 120], atol=3)       # centred


def test_texture_trust_is_low_in_flat_colour():
    from assetgen.capture.camera import texture_trust

    rgb = np.full((64, 64, 3), 0.5)
    rgb[:32, :32] = np.random.default_rng(0).random((32, 32, 3))    # detail in one corner, flat elsewhere
    pixels = np.array([[16.5, 16.5], [48.5, 48.5]], np.float32)
    detail, flat = texture_trust(rgb, pixels, floor=0.05)
    assert detail == 1.0 and flat == 0.05


def test_cotracker_weights_already_on_disk_are_used(tmp_path, monkeypatch):
    from assetgen import thirdparty

    spec = dict(thirdparty.COTRACKER, dir=tmp_path / "co-tracker")
    monkeypatch.setattr(thirdparty, "COTRACKER", spec)
    monkeypatch.setattr(thirdparty, "checkout", lambda *a, **k: None)
    weights = tmp_path / "co-tracker" / "checkpoints" / "scaled_offline.pth"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"w")
    assert thirdparty.require_capture(log=lambda *_: None) == weights


def test_silhouette_masks_and_distances():
    from assetgen.capture.silhouette import Silhouette, masks

    frames = np.full((2, 40, 60, 3), 255, np.uint8)
    frames[:, 10:30, 20:40] = (200, 120, 40)                   # a box on a white background
    mask = masks(frames)
    assert mask[0, 20, 30] and not mask[0, 2, 2] and abs(int(mask[0].sum()) - 20 * 20) <= 4  # corners may round
    s = Silhouette(mask, samples=200)
    ys, xs = np.mgrid[10:30:2, 20:40:2]
    covering = torch.tensor(np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1), dtype=torch.float32)[None]
    outside, uncovered = s.distances(covering, np.array([0]))
    assert float(outside) < 0.05 and float(uncovered) < 2.0
    shifted = covering + torch.tensor([25.0, 0.0])             # moved off the box to the right
    outside, uncovered = s.distances(shifted, np.array([0]))
    assert float(outside) > 5 and float(uncovered) > 5


def test_capture_refuses_a_video_that_does_not_start_on_the_start_frame(creature_glb, tmp_path):
    import imageio.v3 as iio

    frames = np.full((8, 160, 160, 3), 255, np.uint8)
    frames[:, 40:120, 60:100] = (30, 90, 200)                  # some other picture, as a reference-mode video draws
    iio.imwrite(tmp_path / "other.mp4", frames, fps=24)
    with pytest.raises(ValueError, match="does not start on the start frame"):
        capture_run.capture(creature_glb, "An object waves.", tmp_path / "clip", VideoSpec(width=160, height=160),
                            video=tmp_path / "other.mp4", device="cpu", log=lambda *_: None)


def reach(rig: RigModel, frames: int):
    """The arm swinging forward and back towards a camera in front (about the x axis, in depth), legs still."""
    t = torch.arange(frames, dtype=torch.float32)
    rot, tr = rig.zeros(frames)
    rot[:, rig.names.index("arm"), 0] = 0.9 * torch.sin(2 * np.pi * t / 24) * torch.clamp(t / 6, max=1)
    return rot, tr


def test_a_second_camera_sees_what_the_first_cannot(creature_glb):
    """An arm swinging towards a camera in front barely moves in its picture; side on, it sweeps across it."""
    from assetgen.capture.fit import View, fit_views

    g = AnimatedGLB(creature_glb)
    rig = RigModel(g)
    truth = reach(rig, 24)
    with torch.no_grad():
        rest = rig.pose_points(rig.vertex_basis(), *rig.zeros(1))[0].numpy()

    def view(yaw):
        cam = start_camera(rest, 192, 192, yaw_deg=yaw)
        _, mask, face, bary = render_start(rest, rig.faces, cam, g.uvs, g.texture)
        seeds = seed_points(mask, face, bary, 400, inset=1)
        return View(cam, seeds, *track.exact(rig, *truth, seeds, cam))

    opts = FitOptions(iterations=250, refine=60)
    front = view(0.0)

    def arm_error(views):
        r = fit_views(rig, views, opts, log=lambda *_: None)
        return bench.per_joint_error(rig, (r.rotation, r.translation), truth)["arm"]

    alone = arm_error([front])
    both = arm_error([front, view(90.0)])
    assert both < 0.5 * alone, (alone, both)


def test_alignment_puts_a_retimed_performance_back_in_step():
    from assetgen.capture.align import resample, warp

    t = np.arange(90, dtype=np.float64)
    a = np.sin(2 * np.pi * t / 30)[:, None]
    where_b = t + 6 * np.sin(2 * np.pi * t / 89)              # b is a, running ahead then behind
    b = np.sin(2 * np.pi * np.clip(where_b, 0, 89) / 30)[:, None]
    feats = lambda x: np.c_[x, 4 * np.gradient(x[:, 0])]  # noqa: E731
    w = warp(feats(a), feats(b))
    assert w[0] == 0 and w[-1] == 89 and np.all(np.diff(w) >= 0)
    assert np.abs(resample(b, w) - a).mean() < 0.4 * np.abs(b - a).mean()


def test_capture_from_side_by_side_panels(creature_glb, tmp_path, monkeypatch):
    """Two cameras' renders of one motion side by side in one video: each panel tracked on its own, one
    skeleton fitted to both."""
    import imageio.v3 as iio

    spec = VideoSpec(width=160, height=160, views=(0.0, 90.0))
    g, rig, cams = capture_run.prepare_views(creature_glb, tmp_path / "clip", spec)
    assert (tmp_path / "clip" / "views" / "0" / "start.png").exists()
    truth = reach(rig, 48)
    panels = [bench.render_video(rig, *truth, cam, g.uvs, g.texture, light=False) for cam, _, _ in cams]
    split = np.concatenate(panels, axis=2)
    split[:, :, 160 - capture_run.DIVIDER:160 + capture_run.DIVIDER] = capture_run.DIVIDER_GREY
    iio.imwrite(tmp_path / "split.mp4", split, fps=24)
    exact = {id(seeds): track.exact(rig, *truth, seeds, cam) for cam, seeds, _ in cams}

    def tracker(frames, seeds, **_):  # the seeds are rebuilt by capture; match them by their pixels
        for cam, s, _ in cams:
            if np.array_equal(s.pixels, seeds.pixels) and frames.shape[2] == 160:
                return exact[id(s)]
        raise AssertionError("unexpected seeds")

    monkeypatch.setattr(track, "cotracker", tracker)
    entry = capture_run.capture(creature_glb, "An object swings its arm. [video]", tmp_path / "clip", spec,
                                video=tmp_path / "split.mp4", device="cpu", opts=FitOptions(iterations=200, refine=40),
                                log=lambda *_: None)
    report = json.loads((tmp_path / "clip" / "swings_its_arm.json").read_text())
    assert report["views"] == [0.0, 90.0] and len(report["fit"]["views"]) == 2
    assert all(v["residual_px"]["mean"] < 1.0 for v in report["fit"]["views"])
    assert (tmp_path / "clip" / "start_0_90.png").exists() and Path(entry["glb"]).exists()


def test_capture_from_separate_clips_lines_them_up(creature_glb, tmp_path, monkeypatch):
    """Two cameras, each with its own video of the motion performed with its own timing: the clips are lined
    up in time before one skeleton is fitted to both."""
    import imageio.v3 as iio

    spec = VideoSpec(width=160, height=160, views=(0.0, 90.0), layout="clips")
    g, rig, cams = capture_run.prepare_views(creature_glb, tmp_path / "clip", spec)
    truth = reach(rig, 48)
    performances = [truth, bench.performed_again(truth, 1, amplitude=0.0)]
    exact, paths = {}, []
    for k, ((cam, seeds, _), motion) in enumerate(zip(cams, performances)):
        paths.append(tmp_path / f"clip{k}.mp4")
        iio.imwrite(paths[-1], bench.render_video(rig, *motion, cam, g.uvs, g.texture, light=False), fps=24)
        exact[k] = (seeds.pixels, track.exact(rig, *motion, seeds, cam))

    def tracker(frames, seeds, **_):
        return next(t for pixels, t in exact.values() if np.array_equal(pixels, seeds.pixels))

    monkeypatch.setattr(track, "cotracker", tracker)
    capture_run.capture(creature_glb, "An object swings its arm. [video]", tmp_path / "clip", spec, video=paths,
                        device="cpu", opts=FitOptions(iterations=200, refine=40), log=lambda *_: None)
    report = json.loads((tmp_path / "clip" / "swings_its_arm.json").read_text())
    assert report["layout"] == "clips" and len(report["alignment"]) == 1
    assert all(v["residual_px"]["mean"] < 1.5 for v in report["fit"]["views"])
