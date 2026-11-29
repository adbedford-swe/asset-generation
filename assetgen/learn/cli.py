"""assetgen learn: the dedicated models of motion from video.

  assetgen learn corr-train --characters chars/ --out corr.pt        surface correspondence (replaces CoTracker)
  assetgen learn init-train --characters chars/ --out init.pt        a starting motion for the fitter
  assetgen learn score clips/apeman/*.json                           how good captured clips are, and why
  assetgen learn rate clips/apeman/waves.json good                   teach the scorer
  assetgen learn score-train                                         ... from the ratings
  assetgen learn harvest --characters outputs/ --prompts motions.txt --out harvest/   data for UniMate
"""
from __future__ import annotations

import sys

COMMANDS = {
    "corr-train": ("corr", lambda m, rest: m.main(rest)),
    "init-train": ("init", lambda m, rest: m.main(rest)),
    "score": ("score", lambda m, rest: m.main(["score", *rest])),
    "rate": ("score", lambda m, rest: m.main(["rate", *rest])),
    "score-train": ("score", lambda m, rest: m.main(["train", *rest])),
    "harvest": ("harvest", lambda m, rest: m.main(rest)),
}


def main(argv=None) -> None:
    import importlib

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS:
        print(__doc__)
        raise SystemExit(0 if not argv or argv[0] in ("-h", "--help") else 2)
    module, run = COMMANDS[argv[0]]
    run(importlib.import_module(f"assetgen.learn.{module}"), argv[1:])


if __name__ == "__main__":
    main()
