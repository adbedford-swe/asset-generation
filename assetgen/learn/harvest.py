"""Motion data for UniMate, made with the video model: text-to-motion distilled from MiniMax-H3.

UniMate makes motion from text in seconds but only knows its training vocabulary; MiniMax-H3 and capture
know far more and take minutes a clip. Harvesting runs capture over characters x motion prompts, keeps
the clips that score well (:mod:`assetgen.learn.score`), and writes them the way UniMate's own pipeline
takes extra training assets ("general" dataset):

    <out>/
      clips/<character>/...                    every capture, as capture writes it
      unimate/animation/<asset>.glb            each character with its kept clips, an animation each, named
                                               <action> (UniMate's exporter names clips <asset>-<action>)
      unimate/motion_captions.json             "<asset>-<action>": the motion prompt
      unimate/finetune_config.json             the released model's config, training on these clips
      harvest.json                             what was tried, scored and kept
      finetune.sh                              UniMate's export, feature extraction and training on that data

Harvesting is resumable: a clip already captured is scored again, not remade.

    assetgen learn harvest --characters outputs/ --prompts motions.txt --out harvest/ --candidates 2
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

FINETUNE = r"""#!/bin/bash
# Fine-tune UniMate on the harvested clips: UniMate's own export and feature extraction, then training resumed
# from the released checkpoint with finetune_config.json (the released model's config, training only on these
# clips, at a fifth of its learning rate, for {steps} steps past the checkpoint). UniMate's trainer logs to
# TensorBoard: install it with `uv sync --extra train` first.
set -euo pipefail
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
UNIMATE="${{UNIMATE:-{unimate}}}"
cd "$UNIMATE"
# Every step runs through assetgen's shim, which fixes UniMate for this environment (Blender's action slots,
# torch's Sampler) without changing it, and builds the model at the released run's sizes.
export ASSETGEN_UNIMATE_SIZES={sizes}
python -m assetgen.unimate_compat --blender -m data_process.motion_export.export_general \
    --input "$HERE/unimate/animation" --output_dir "$HERE/unimate/export" --fps 30 --no-vis
cp "$HERE/unimate/motion_captions.json" "$HERE/unimate/export/"
python -m assetgen.unimate_compat -m data_process.feature_extraction.extract_features --dataset_type general \
    --data_dir "$HERE/unimate/export" --save_dir "$HERE/unimate/features" --no-vis
python -m assetgen.unimate_compat -m unimate.training.train --config "$HERE/unimate/finetune_config.json" \
    --resume "{checkpoint}"
"""


def asset_name(text: str) -> str:
    """A name UniMate's exporter keeps as one object type: no "-", no spaces."""
    return re.sub(r"[-\s]+", "_", text.strip()) or "asset"


def find_asset(source: Path) -> Path:
    """The rigged character of a run folder (UniMate's canonical asset when the motion stage made one,
    else the rig), or ``source`` itself when it is a .glb."""
    source = Path(source)
    if source.suffix.lower() == ".glb":
        return source
    for pattern in ("3_motion/asset/*.glb", "2_rig/rigged.glb"):
        found = sorted(source.glob(pattern))
        if found:
            return found[0]
    raise FileNotFoundError(f"no rigged character in {source}")


def characters(paths: list[Path]) -> list[tuple[str, Path]]:
    """(name, rigged glb) for each run folder or .glb, and for each run folder inside a folder given."""
    out = []
    for p in map(Path, paths):
        candidates = [p] if p.suffix.lower() == ".glb" or (p / "2_rig").exists() else sorted(p.iterdir())
        for c in candidates:
            try:
                asset = find_asset(c)
            except (FileNotFoundError, NotADirectoryError):
                continue
            out.append((asset_name(c.stem if c.suffix else c.name), asset))
    return out


def write_finetune(out: Path, steps: int = 20000) -> Path:
    """``unimate/finetune_config.json`` and ``finetune.sh`` in ``out``: UniMate's released config, training on
    the harvested clips only (the "general" dataset) at a fifth of its learning rate, for ``steps`` past the
    released checkpoint, and the script that exports, extracts features and trains."""
    from ..thirdparty import unimate_dir, unimate_exp_dir

    out = Path(out)
    checkpoints = sorted((unimate_exp_dir() / "checkpoints").glob("*.pt"))
    checkpoint = checkpoints[-1] if checkpoints else Path("checkpoint_step_0.pt")
    numbers = re.findall(r"\d+", checkpoint.stem)
    done = int(numbers[-1]) if numbers else 0
    base = unimate_exp_dir() / "config.json"
    config = json.loads(base.read_text()) if base.exists() else {}
    config["general"] = {"path": (out / "unimate" / "features").as_posix()}
    dataset = config.setdefault("dataset", {})
    dataset["dataset_list"] = ["general"]
    if "sampler_dataset_weights" in dataset:
        dataset["sampler_dataset_weights"] = {"general": 1.0}
    training = config.setdefault("training", {})
    training["learning_rate"] = float(training.get("learning_rate", 1e-4)) / 5
    training["num_steps"] = done + steps
    config.setdefault("experiment", {})["output_dir"] = (out / "unimate" / "run").as_posix()
    (out / "unimate").mkdir(parents=True, exist_ok=True)
    (out / "unimate" / "finetune_config.json").write_text(json.dumps(config, indent=2))
    script = out / "finetune.sh"
    with open(script, "w", encoding="utf-8", newline="\n") as f:
        f.write(FINETUNE.format(unimate=unimate_dir().as_posix(), checkpoint=checkpoint.as_posix(), steps=steps,
                                sizes=f"{dataset.get('max_joints', 70)},{dataset.get('max_depth', 20)}"))
    return script


def write_animations(done: dict, chars: list[tuple[str, Path]], animation: Path, log=print) -> None:
    """One .glb per character in ``animation`` with all its kept clips, an animation each named after its
    clip, travel kept: UniMate's exporter takes the file name as the character and each animation as a clip."""
    from ..finalize import merge_clips

    for name, _ in chars:
        kept = [{"glb": d["glb"], "prompt": d["prompt"], "loop": False}
                for key, d in sorted(done.items()) if key.startswith(f"{name}-") and d.get("kept") and d.get("glb")]
        target = animation / f"{name}.glb"
        if not kept:
            target.unlink(missing_ok=True)
            continue
        merge_clips(kept, target, log=lambda *_: None)
        log(f"[harvest] {target.name}: {len(kept)} clips")


def harvest(sources: list[Path], prompts: list[str], out: Path, spec=None, min_score: float = 0.7,
            seed: int = 0, device: str = "cuda", steps: int = 20000, log=print) -> dict:
    from ..animate import clip_name, split_prompt
    from ..capture.run import capture_best
    from ..capture.video import VideoSpec

    spec = spec or VideoSpec.from_env()
    out = Path(out)
    animation = out / "unimate" / "animation"
    animation.mkdir(parents=True, exist_ok=True)
    captions_path = out / "unimate" / "motion_captions.json"
    captions = json.loads(captions_path.read_text()) if captions_path.exists() else {}
    log_path = out / "harvest.json"
    done = json.loads(log_path.read_text()) if log_path.exists() else {}
    chars = characters(sources)
    if not chars:
        raise SystemExit(f"no rigged characters in {', '.join(map(str, sources))}")
    log(f"[harvest] {len(chars)} characters x {len(prompts)} prompts")
    for name, asset in chars:
        for k, prompt in enumerate(prompts):
            text, loops = split_prompt(prompt)
            action = clip_name(text)
            key = f"{name}-{action}"
            folder = out / "clips" / name
            record_path = folder / f"{action}.json"
            if key in done and record_path.exists():
                log(f"[harvest] {key}: already captured")
            else:
                try:
                    capture_best(asset, prompt, folder, spec, None, seed + 97 * k, device=device, log=log)
                except Exception as e:  # one failed capture does not stop the harvest
                    log(f"[harvest] {key}: failed: {type(e).__name__}: {e}")
                    done[key] = {"prompt": text, "score": 0.0, "kept": False, "error": str(e)}
                    log_path.write_text(json.dumps(done, indent=2))
                    continue
            record = json.loads(record_path.read_text())
            value = record["score"]["score"]
            kept = value >= min_score
            done[key] = {"prompt": text, "loop": loops, "score": value, "kept": kept,
                         "reasons": record["score"]["reasons"]}
            if kept:
                captions[key] = text if text.endswith(".") else text + "."
                done[key]["glb"] = record["entry"]["glb"]
            else:
                captions.pop(key, None)
            log(f"[harvest] {key}: score {value:.2f}, {'kept' if kept else 'left out'}")
            log_path.write_text(json.dumps(done, indent=2))
            captions_path.write_text(json.dumps(captions, indent=2))
    write_animations(done, chars, animation, log)
    script = write_finetune(out, steps)
    kept = sum(1 for d in done.values() if d.get("kept"))
    log(f"[harvest] kept {kept} of {len(done)} clips; fine-tune UniMate on them with: bash {script}")
    return done


def main(argv=None) -> None:
    from ..capture.video import VideoSpec, parse_views

    ap = argparse.ArgumentParser(description="Capture characters x motion prompts with the video model, keep "
                                             "the clips that score well, and lay them out for UniMate")
    ap.add_argument("--characters", nargs="+", required=True,
                    help="rigged characters: run folders, .glb files, or folders of run folders")
    ap.add_argument("--prompts", required=True, help="a text file, one motion prompt per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-score", type=float, default=0.7)
    ap.add_argument("--candidates", type=int, default=None, help="videos per clip, keeping the best-scoring")
    ap.add_argument("--views", default=None, help="cameras, as for capture (default two, at 45,-45)")
    ap.add_argument("--video-url", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--finetune-steps", type=int, default=20000, help="UniMate training steps past its checkpoint")
    a = ap.parse_args(argv)
    prompts = [line.strip() for line in Path(a.prompts).read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#")]
    spec = VideoSpec.from_env(url=a.video_url, views=parse_views(a.views) or None, candidates=a.candidates)
    harvest(a.characters, prompts, Path(a.out), spec, a.min_score, a.seed, a.device, a.finetune_steps)


if __name__ == "__main__":
    main()
