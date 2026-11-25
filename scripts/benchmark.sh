#!/bin/bash
# The paper's benchmark of one policy: 34 terrain kinds, 2 terrain seeds, nominal / light / full domain randomization,
# then the export of its robot bundle with a check against training's networks and a MuJoCo sim-to-sim run on the CPU.
#   bash scripts/benchmark.sh CKPT NAME
# Results in runs/benchmark/ (BENCH_DIR): NAME[_drlite|_drfull]_s{1,2}.json / .log, NAME_s2s.json; the bundle in
# deploy/NAME. Summarize with: python scripts/benchmark_table.py NAME ...
set -euo pipefail
cd "$(dirname "$0")/.."
CK=$1; N=$2; O=${BENCH_DIR:-runs/benchmark}; PY=.venv/bin/python
mkdir -p "$O"
# the deploy check: training's networks and the exported runtimes on the same inputs (one seed, noise-free sensors),
# then the bundle, checked on those inputs, and its MuJoCo sim-to-sim on the CPU beside the GPU benchmark
$PY scripts/evaluate.py "$CK" --per_cell 1 --levels 4 --seconds 3 --terrain_set complex --terrain_seed 1 --eval_dr none \
  --parity --perc_parity --perc_ideal --perc_latency 0,0 --dump_deploy "$O/${N}_dump.npz" > "$O/${N}_dump.log" 2>&1
$PY scripts/export_bundle.py "$CK" --out "deploy/$N" --dump "$O/${N}_dump.npz" > "$O/${N}_export.log" 2>&1
CUDA_VISIBLE_DEVICES= $PY scripts/sim2sim.py "deploy/$N" --kinds flat,rough,stairs_up,stairs_down,gaps,stones --levels 2,5,8 \
  --episodes 8 --map_latency 4 --workers "${S2S_WORKERS:-16}" --out_json "$O/${N}_s2s.json" > "$O/${N}_s2s.log" 2>&1 &
S2S=$!
$PY scripts/evaluate.py "$CK" --out "$O/$N" > "$O/${N}_bench.log" 2>&1
wait $S2S
$PY scripts/benchmark_table.py "$N" --dir "$O"
echo "MuJoCo sim-to-sim: $(tail -1 "$O/${N}_s2s.log")"
