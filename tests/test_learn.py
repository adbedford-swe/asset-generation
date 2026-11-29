"""Dedicated models of the motion-from-video pipeline (assetgen.learn)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from assetgen.capture import run as capture_run
from assetgen.capture.video import VideoSpec
from assetgen.learn import score
from tests.test_capture import creature


def record(residual=0.6, kept=0.95, seam=0.2, overlap=0.93, jerk=200.0, views=None):
    return {"fit": {"residual_px": {"mean": residual}, "kept_share": kept, **({"views": views} if views else {})},
            "loop": {"seam": seam}, "outline": [{"mean": overlap, "min": overlap, "p10": overlap}],
            "motion_stats": {"joint_speed_p99": 300.0, "jerk_p99": jerk, "sinks": 0.002, "skate": 0.03,
                             "still": 0.1}}


def test_a_clip_whose_outline_misses_the_video_scores_low_and_says_why():
    good = score.score(record())
    stuck = score.score(record(overlap=0.80))
    assert good["score"] > 0.9 and stuck["score"] < good["score"] - 0.3
    assert any("outline" in r for r in stuck["reasons"]) and not good["reasons"]


def test_cameras_that_disagree_score_low():
    views = [{"residual_px": {"mean": 0.5}, "dropped_by_bone": {}},
             {"residual_px": {"mean": 3.0}, "dropped_by_bone": {"bone_9": 0.7}}]
    result = score.score(record(views=views))
    assert result["measures"]["disagreement"] == pytest.approx(6.0)
    assert any("disagree" in r for r in result["reasons"]) and any("overruled" in r for r in result["reasons"])


def test_the_scorer_learns_from_ratings(tmp_path):
    ratings = tmp_path / "ratings.jsonl"
    rng = np.random.default_rng(0)
    for k in range(12):
        good = k % 2 == 0
        path = tmp_path / f"clip{k}.json"
        path.write_text(json.dumps(record(overlap=0.95 if good else rng.uniform(0.70, 0.85),
                                          residual=rng.uniform(0.4, 2.5))))
        score.rate(path, good, ratings)
    model = score.train(ratings, tmp_path / "scorer.json")
    assert model["accuracy"] == 1.0 and model["weights"]["outline"] < model["weights"]["residual"]
    assert score.score(record(), model)["score"] > score.score(record(overlap=0.75), model)["score"]


def test_capture_keeps_the_best_candidate(tmp_path, monkeypatch):
    values = {42: 0.4, 43: 0.9, 44: 0.6}

    def fake(asset, prompt, folder, spec, subject, seed, log=print, **_):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "waves.glb").write_text(f"seed {seed}")
        entry = {"glb": str(folder / "waves.glb"), "prompt": "An object waves."}
        (folder / "waves.json").write_text(json.dumps({"score": {"score": values[seed]}, "entry": entry}))
        return entry

    monkeypatch.setattr(capture_run, "capture", fake)
    entry = capture_run.capture_best(Path("asset.glb"), "An object waves.", tmp_path / "clip",
                                     VideoSpec(candidates=3), seed=42, log=lambda *_: None)
    assert (tmp_path / "clip" / "waves.glb").read_text() == "seed 43"
    assert entry["glb"] == str(tmp_path / "clip" / "waves.glb")
    kept = json.loads((tmp_path / "clip" / "waves.json").read_text())
    assert [c["seed"] for c in kept["candidates"]] == [42, 43, 44]


def test_training_samples_carry_exact_surface_coordinates(tmp_path):
    from assetgen.learn import data

    char = data.load_character(creature(tmp_path / "creature.glb"))
    s = data.sample(char, np.random.default_rng(0), size=96)
    for key in ("start", "frame"):
        mask, coords = s[f"{key}_mask"], s[f"{key}_coords"]
        assert mask.any() and coords[mask].min() >= 0 and coords[mask].max() <= 1 + 1e-5
        assert np.all(coords[~mask] == 0)
    assert np.abs(s["frame_coords"] - s["start_coords"]).max() > 0.05     # the frame moved


def test_correspondence_model_trains_and_tracks(tmp_path):
    from assetgen.capture.camera import render_start, seed_points, start_camera
    from assetgen.learn import corr, data

    char = data.load_character(creature(tmp_path / "creature.glb"))
    model = corr.CorrNet(layers=1)
    batch = data.batch([char], np.random.default_rng(0), 2, size=64)
    before, _ = corr.loss(model, batch)
    optim = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(15):
        value, _ = corr.loss(model, batch)
        optim.zero_grad()
        value.backward()
        optim.step()
    assert float(value) < float(before)
    rig = char.rig
    cam = start_camera(char.rest, 64, 64)
    rgb, mask, face, bary = render_start(char.rest, rig.faces, cam, char.glb.uvs, char.glb.texture)
    seeds = seed_points(mask, face, bary, 40, inset=1)
    frames = np.repeat((rgb * 255).astype(np.uint8)[None], 3, axis=0)
    tracks, sure = corr.track(model.eval(), frames, seeds, rig, cam, rgb, mask, size=64, log=lambda *_: None)
    assert tracks.shape == (3, len(seeds.pixels), 2) and sure.shape == (3, len(seeds.pixels))
    assert np.allclose(tracks[0], seeds.pixels)


def test_world_deltas_give_back_the_rigs_own_motion(tmp_path):
    from assetgen.learn import data, init

    char = data.load_character(creature(tmp_path / "creature.glb"))
    rig = char.rig
    rot, tr = data.procedural_motion(rig, 12, np.random.default_rng(3))
    delta, hub = init.world_deltas(rig, rot, tr)
    rot2, tr2 = init.local_rotations(rig, delta, hub)
    basis = rig.vertex_basis()
    error = (rig.pose_points(basis, rot, tr) - rig.pose_points(basis, rot2, tr2)).norm(dim=-1).max() / rig.size
    assert float(error) < 1e-3


def test_the_initialiser_trains_and_predicts_a_motion_the_fitter_can_start_from(tmp_path):
    from assetgen.capture import track
    from assetgen.capture.camera import render_start, seed_points, start_camera
    from assetgen.capture.fit import FitOptions, View, fit_views
    from assetgen.learn import data, init

    char = data.load_character(creature(tmp_path / "creature.glb"))
    model = init.InitNet(dim=32, layers=1)
    rng = np.random.default_rng(0)
    b = init.batch([char], rng, 2, frames=8)
    before, _ = init.loss(model, b, "cpu")
    optim = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(20):
        value, _ = init.loss(model, b, "cpu")
        optim.zero_grad()
        value.backward()
        optim.step()
    assert float(value) < float(before)
    rig = char.rig
    rot, tr = data.procedural_motion(rig, 8, rng)
    cam = start_camera(char.rest, 96, 96)
    _, mask, face, bary = render_start(char.rest, rig.faces, cam)
    seeds = seed_points(mask, face, bary, 60, inset=1)
    view = View(cam, seeds, *track.exact(rig, rot, tr, seeds, cam))
    start = init.predict(model.eval(), rig, [view])
    assert start[0].shape == rot.shape and start[1].shape == tr.shape
    assert torch.allclose(start[0][0], torch.zeros_like(start[0][0]), atol=1e-4)
    fit_views(rig, [view], FitOptions(iterations=20, refine=0, stages=1), log=lambda *_: None, start=start)


def test_views_can_have_their_own_elevation():
    from assetgen.capture.video import VideoSpec, angles, label, parse_views

    views = parse_views("45,-45,0@70")
    assert views == (45.0, -45.0, (0.0, 70.0)) and [label(v) for v in views] == ["45", "-45", "0@70"]
    assert angles(views[2]) == (0.0, 70.0) and angles(45.0)[1] == 10.0
    assert VideoSpec.from_env(views=views).yaws() == views


def test_harvest_keeps_good_clips_one_character_file_each_for_unimate(tmp_path, monkeypatch):
    from assetgen.capture import clip, motion
    from assetgen.capture.rig import RigModel
    from assetgen.gltf_anim import AnimatedGLB
    from assetgen.learn import harvest
    from tests.test_capture import swing

    glb = creature(tmp_path / "creature.glb")
    rig = RigModel(AnimatedGLB(glb))
    scores = {"waves": 0.9, "jumps_in_place": 0.3, "stomps": 0.8}

    def fake(asset, prompt, folder, spec, subject, seed, **_):
        from assetgen.animate import clip_name, split_prompt

        name = clip_name(split_prompt(prompt)[0])
        rot, tr = swing(rig, 24)
        path = clip.write(asset, rig, motion.Motion(rot, tr, torch.zeros(24, 2)), 24, folder / f"{name}.glb", name)
        (folder / f"{name}.json").write_text(json.dumps({"score": {"score": scores[name], "reasons": []},
                                                         "entry": {"glb": str(path)}}))

    monkeypatch.setattr(capture_run, "capture_best", fake)
    monkeypatch.setenv("ASSETGEN_THIRD_PARTY", str(tmp_path / "third_party"))
    import importlib

    from assetgen import thirdparty
    importlib.reload(thirdparty)
    done = harvest.harvest([glb], ["An object waves.", "An object jumps in place. [once]", "An object stomps."],
                           tmp_path / "harvest", VideoSpec(), log=lambda *_: None)
    importlib.reload(thirdparty)
    assert {k: v["kept"] for k, v in done.items()} == {"creature-waves": True, "creature-jumps_in_place": False,
                                                       "creature-stomps": True}
    merged = AnimatedGLB(tmp_path / "harvest" / "unimate" / "animation" / "creature.glb")
    assert sorted(merged.animations) == ["stomps", "waves"]
    captions = json.loads((tmp_path / "harvest" / "unimate" / "motion_captions.json").read_text())
    assert captions == {"creature-waves": "An object waves.", "creature-stomps": "An object stomps."}
    assert (tmp_path / "harvest" / "finetune.sh").exists()
    config = json.loads((tmp_path / "harvest" / "unimate" / "finetune_config.json").read_text())
    assert config["dataset"]["dataset_list"] == ["general"]
