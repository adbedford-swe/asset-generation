#!/bin/bash
# Train the dedicated models and measure them against CoTracker and the plain fitter on the reach benchmark.
# Two GPUs: the correspondence model trains on cuda:0 while the initialiser trains on cuda:1.
#
#   bash bench/rig.sh [steps]        (default 20000; models resume if bench/models/*.pt exist)
#
# Results land in bench/results/<run>/bench.json with a contact sheet each, and a table at the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
STEPS="${1:-20000}"
MODELS=bench/models
RESULTS=bench/results
mkdir -p "$MODELS" "$RESULTS"

uv run assetgen learn corr-train --characters bench/characters --out "$MODELS/corr.pt" --steps "$STEPS" \
    --device cuda:0 > "$MODELS/corr.log" 2>&1 &
CORR=$!
uv run assetgen learn init-train --characters bench/characters --out "$MODELS/init.pt" --steps "$STEPS" \
    --device cuda:1 > "$MODELS/init.log" 2>&1 &
INIT=$!
wait "$CORR" || { tail -20 "$MODELS/corr.log"; exit 1; }
wait "$INIT" || { tail -20 "$MODELS/init.log"; exit 1; }

bench() {
    local name="$1"; shift
    echo "== $name"
    uv run assetgen capture bench --glb bench/apeman_reach.glb --anim reach --out "$RESULTS/$name" \
        --device cuda "$@" 2>&1 | tee "$RESULTS/$name.log" | grep '^\[bench\]' || true
}
bench cotracker            --tracker cotracker --yaw=45,-45
bench corr                 --tracker corr --corr-model "$MODELS/corr.pt" --yaw=45,-45
bench cotracker_init       --tracker cotracker --yaw=45,-45 --init-model "$MODELS/init.pt"
bench corr_init            --tracker corr --corr-model "$MODELS/corr.pt" --yaw=45,-45 --init-model "$MODELS/init.pt"
bench cotracker_overhead   --tracker cotracker --yaw=45,-45,0@70
bench corr_overhead        --tracker corr --corr-model "$MODELS/corr.pt" --yaw=45,-45,0@70

uv run python - "$RESULTS" <<'EOF'
import json, sys
from pathlib import Path

print(f"\n{'run':22} {'error':>7} {'across':>7} {'along':>7}  {'track s':>7} {'fit s':>6}  worst bones")
for path in sorted(Path(sys.argv[1]).glob("*/bench.json")):
    r = json.loads(path.read_text())
    fit = r["error"]["fit"]
    worst = sorted(r["error_by_joint"].items(), key=lambda kv: -kv[1])[:3]
    print(f"{path.parent.name:22} {fit['vertex_mean']:7.2%} {fit['across_view']:7.2%} {fit['along_view']:7.2%}  "
          f"{r['seconds']['track']:7.0f} {r['seconds']['fit']:6.0f}  "
          + ", ".join(f"{n} {e:.1%}" for n, e in worst))
EOF
