"""How good a captured clip is, from what capture measured, so a pipeline can make several and keep the best.

Every clip's record (``<clip>.json``) says how well the fit explains the video, and its motion can be
checked for being physically plausible. Each measure has a level that is fine and one that is bad,
measured on clips that were and were not; between them it costs a share of the score:

    residual      the tracks' mean miss of the fitted motion (pixels)
    lost          the share of tracked points dropped as lost or contradicted
    disagreement  how much worse the worst camera fits than the best (several cameras)
    overruled     the largest share of one bone's observations a camera was overruled on
    seam          how well a loop's ends meet
    speed, jerk   joints turning implausibly fast, or snapping between poses
    sinks, skate  the body going through the ground, or resting points sliding along it
    still         the share of the clip in which nothing moves (a clip that gets stuck)
    outline       how far the fitted body's outline is from the video's in its worst tenth of frames (a limb
                  the fit left behind while the video moves it: a stuck wave scored 0.81 overlap, fixed 0.93)

Ratings (``assetgen learn rate <clip.json> good|bad``) teach it: once there are enough of both, a logistic
model on the same measures, starting from the hand-set levels, replaces the fixed weights.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# measure: (fine, bad)
LEVELS = {
    "residual": (1.0, 3.0),
    "lost": (0.10, 0.40),
    "disagreement": (1.5, 4.0),
    "overruled": (0.20, 0.60),
    "seam": (0.30, 1.00),
    "speed": (600.0, 1800.0),
    "jerk": (500.0, 2000.0),
    "sinks": (0.01, 0.05),
    "skate": (0.05, 0.25),
    "still": (0.60, 0.95),
    "outline": (0.10, 0.22),
}
REASONS = {
    "residual": "the fitted motion misses the tracks by {v:.1f} px",
    "lost": "{v:.0%} of the tracked points were lost or contradicted",
    "disagreement": "the cameras disagree: the worst fits {v:.1f} times worse than the best",
    "overruled": "a camera was overruled on {v:.0%} of a bone's observations",
    "seam": "the loop's ends meet badly (seam {v:.2f})",
    "speed": "joints turn implausibly fast ({v:.0f} degrees a second)",
    "jerk": "joints snap between poses (jerk {v:.0f})",
    "sinks": "the body goes {v:.1%} of its size into the ground",
    "skate": "resting feet slide ({v:.2f} sizes a second)",
    "still": "nothing moves for {v:.0%} of the clip",
    "outline": "the fitted outline misses the video's ({v:.0%} short of full overlap in the worst frames)",
}
DEFAULT_MODEL = Path.home() / ".cache" / "assetgen" / "scorer.json"


def measures(record: dict) -> dict:
    """The measures of a clip's record (its ``<clip>.json``)."""
    fit = record.get("fit", {})
    views = fit.get("views") or []
    misses = [v["residual_px"]["mean"] for v in views] or [fit.get("residual_px", {}).get("mean", 0.0)]
    overruled = max([max(v.get("dropped_by_bone", {}).values(), default=0.0) for v in views], default=0.0)
    s = record.get("motion_stats", {})
    outlines = record.get("outline") or []
    worst_overlap = min([o["p10"] for o in outlines], default=1.0)
    return {"residual": float(fit.get("residual_px", {}).get("mean", 0.0)),
            "lost": 1.0 - float(fit.get("kept_share", 1.0)),
            "disagreement": float(max(misses) / max(min(misses), 0.3)) if len(misses) > 1 else 1.0,
            "overruled": float(overruled),
            "seam": float(record.get("loop", {}).get("seam", 0.0)),
            "speed": float(s.get("joint_speed_p99", 0.0)), "jerk": float(s.get("jerk_p99", 0.0)),
            "sinks": float(s.get("sinks", 0.0)), "skate": float(s.get("skate", 0.0)),
            "still": float(s.get("still", 0.0)), "outline": 1.0 - float(worst_overlap)}


def penalties(m: dict) -> dict:
    """Each measure between its fine (0) and bad (1) level."""
    return {k: float(np.clip((m[k] - fine) / (bad - fine), 0.0, 1.0)) for k, (fine, bad) in LEVELS.items()}


def score(record: dict, model: dict | None = None) -> dict:
    """``{"score": 0..1, "reasons": [...], "measures": {...}}``; higher is better. ``model`` is a trained
    scorer (:func:`train`); without one, each measure past its fine level costs up to 60% of the score."""
    m = measures(record)
    p = penalties(m)
    if model:
        z = model["bias"] + sum(model["weights"][k] * p[k] for k in LEVELS)
        value = 1 / (1 + math.exp(-z))
    else:
        value = float(np.prod([1 - 0.6 * v for v in p.values()]))
    reasons = [REASONS[k].format(v=m[k]) for k, v in sorted(p.items(), key=lambda kv: -kv[1]) if v >= 0.3]
    return {"score": round(value, 4), "reasons": reasons, "measures": {k: round(v, 4) for k, v in m.items()}}


def load_model(path: Path | None = None) -> dict | None:
    path = Path(path or DEFAULT_MODEL)
    return json.loads(path.read_text()) if path.exists() else None


def rate(record_path: Path, good: bool, ratings: Path) -> None:
    """Add a rating of the clip whose record is ``record_path`` to ``ratings`` (JSON lines)."""
    record = json.loads(Path(record_path).read_text())
    ratings.parent.mkdir(parents=True, exist_ok=True)
    with open(ratings, "a", encoding="utf-8") as f:
        f.write(json.dumps({"record": str(record_path), "good": bool(good), "measures": measures(record)}) + "\n")


def train(ratings: Path, out: Path | None = None, steps: int = 2000, l2: float = 0.05) -> dict:
    """A logistic model on the measures' penalties from ``ratings``, starting from the hand-set weights."""
    rows = [json.loads(line) for line in Path(ratings).read_text().splitlines() if line.strip()]
    good = [r for r in rows if r["good"]]
    if len(good) < 3 or len(rows) - len(good) < 3:
        raise SystemExit(f"{ratings} has {len(good)} good and {len(rows) - len(good)} bad clips; rate at least "
                         "3 of each first")
    X = np.array([[penalties(r["measures"])[k] for k in LEVELS] for r in rows])
    y = np.array([1.0 if r["good"] else 0.0 for r in rows])
    w, b = np.full(len(LEVELS), -2.0), 2.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= 0.5 * (X.T @ (p - y) / len(y) + l2 * (w + 2.0))
        b -= 0.5 * float((p - y).mean())
    accuracy = float(((1 / (1 + np.exp(-(X @ w + b))) > 0.5) == (y > 0.5)).mean())
    model = {"weights": dict(zip(LEVELS, (round(float(v), 4) for v in w))), "bias": round(b, 4),
             "ratings": len(rows), "accuracy": round(accuracy, 3)}
    out = Path(out or DEFAULT_MODEL)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=2))
    return model


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Score captured clips, rate them, train the scorer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score clips from their records (<clip>.json)")
    s.add_argument("records", nargs="+")
    s.add_argument("--model", default=None, help=f"a trained scorer (default {DEFAULT_MODEL} when it exists)")
    r = sub.add_parser("rate", help="rate a clip good or bad, to train the scorer")
    r.add_argument("record")
    r.add_argument("verdict", choices=["good", "bad"])
    r.add_argument("--ratings", default=str(DEFAULT_MODEL.with_name("ratings.jsonl")))
    t = sub.add_parser("train", help="train the scorer from the ratings")
    t.add_argument("--ratings", default=str(DEFAULT_MODEL.with_name("ratings.jsonl")))
    t.add_argument("--out", default=str(DEFAULT_MODEL))
    a = ap.parse_args(argv)
    if a.cmd == "score":
        model = load_model(a.model)
        for path in a.records:
            result = score(json.loads(Path(path).read_text()), model)
            print(f"{path}: {result['score']:.2f}" + ("" if not result["reasons"] else
                                                     " (" + "; ".join(result["reasons"]) + ")"))
    elif a.cmd == "rate":
        rate(Path(a.record), a.verdict == "good", Path(a.ratings))
        print(f"rated {a.record} {a.verdict} in {a.ratings}")
    else:
        model = train(Path(a.ratings), Path(a.out))
        print(f"trained on {model['ratings']} ratings ({model['accuracy']:.0%} right on them): {a.out}")


if __name__ == "__main__":
    main()
