"""MuJoCo sim2sim of a deployment bundle (sole.deploy.sim2sim_mujoco): the robot-side runtime (onrobot/) with simulated
head sensors on generated terrain tiles, scored by the commanded crossing. CPU only, one worker per process.

Usage (from the repository root):
  .venv/bin/python scripts/sim2sim.py deploy/sole_g1 --kinds stones,gaps,stairs_up --levels 2,5,8 --episodes 4 \
      --workers 16
  MUJOCO_GL=egl .venv/bin/python scripts/sim2sim.py deploy/sole_g1 --video out.mp4 --video_cell stones/6
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
# CPU only: tens of workers would each open a CUDA context (the terrain's crossability check moves to the GPU when it
# sees one)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402

from sole.deploy.sim2sim_mujoco import DeployRunner, bundle_task, render_video  # noqa: E402

_RUNNER = None


def _init(bundle, opt):
    global _RUNNER
    _RUNNER = DeployRunner(bundle, opt)


def _job(job):
    kind, level, seed = job
    t0 = time.time()
    r = _RUNNER.episode(kind, level, seed)
    r.update(kind=kind, level=level, seed=seed, secs=time.time() - t0)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--kinds", default="", help="comma list (default: the run's terrain set)")
    ap.add_argument("--levels", default="2,5,8")
    ap.add_argument("--episodes", type=int, default=4, help="per (kind, level)")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--vx", type=float, default=0.7)
    ap.add_argument("--sensors", default="real", choices=["ideal", "real"])
    ap.add_argument(
        "--map_latency", type=int, default=2, help="control steps from a sweep's end to the policy (encoder time)"
    )
    ap.add_argument("--delay_ms", type=float, default=0.0, help="actuation latency")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default="")
    ap.add_argument("--video", default="", help="render one episode to this mp4 instead of the benchmark")
    ap.add_argument("--video_cell", default="stones/6")
    a = ap.parse_args()
    opt = {k: getattr(a, k) for k in ("seconds", "vx", "sensors", "map_latency", "delay_ms")}
    task = bundle_task(a.bundle, json.load(open(os.path.join(a.bundle, "meta.json"))))
    opt["task"] = task
    if a.video:
        kind, lv = a.video_cell.split("/")
        render_video(DeployRunner(a.bundle, opt), kind, int(lv), a.seed, a.video, f"sim2sim · {kind} · level {lv}")
        return
    kinds = a.kinds.split(",") if a.kinds else list(task["kinds"])
    levels = [int(x) for x in a.levels.split(",")]
    jobs = [
        (k, lv, a.seed * 100000 + i * 1000 + lv * 37 + e)
        for i, k in enumerate(kinds)
        for lv in levels
        for e in range(a.episodes)
    ]
    t0 = time.time()
    # an executor, not multiprocessing.Pool: a worker that dies or fails to start breaks it and the run stops with an
    # error, where Pool would start replacements without end
    try:
        with ProcessPoolExecutor(
            a.workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(a.bundle, opt)
        ) as ex:
            res = list(ex.map(_job, jobs))
    except BrokenProcessPool as e:
        sys.exit(f"sim2sim: a worker process died or failed to start ({e}); its error is printed above")
    print(
        f"{a.bundle}: sim2sim, {len(jobs)} episodes in {time.time() - t0:.0f} s; sensors {a.sensors}, map latency "
        f"{a.map_latency} steps, actuation delay {a.delay_ms} ms, soles {task['collision']}; terrain "
        f"{task['terrain_set']}"
        f"{' crossable' if task['crossable'] else ''}, stairs to {task['stairs_max'] or 0.20} m"
    )
    print(f"{'kind':16s} " + " ".join(f"L{lv}:succ/fall/along".rjust(20) for lv in levels))
    cells = {}
    for k in kinds:
        row = []
        for lv in levels:
            rs = [r for r in res if r["kind"] == k and r["level"] == lv]
            c = {
                "success": float(np.mean([r["success"] for r in rs])),
                "fall": float(np.mean([r["fell"] for r in rs])),
                "along": float(np.mean([r["along"] for r in rs])),
                "n": len(rs),
            }
            cells[f"{k}/L{lv}"] = c
            row.append(f"{c['success']:.2f}/{c['fall']:.2f}/{c['along']:.2f}".rjust(20))
        print(f"{k:16s} " + " ".join(row))
    print(
        "outcomes: "
        + ", ".join(f"{s} {sum(r['outcome'] == s for r in res)}" for s in ("held", "rim", "fall", "timeout"))
        + " (success: held 1 s after crossing, or reached the tile's rim; a fall or the trial's end before: failure)"
    )
    print(
        f"commanded crossing {np.mean([c['success'] for c in cells.values()]):.3f}, fall "
        f"{np.mean([c['fall'] for c in cells.values()]):.3f}; "
        f"map error ahead {100 * np.mean([r['map_mae'] for r in res]):.1f} cm (bias "
        f"{100 * np.mean([r['map_bias'] for r in res]):+.1f} cm); "
        f"encoder {np.mean([r['perc_ms'] for r in res]):.1f} ms, policy {np.mean([r['pol_ms'] for r in res]):.2f} ms "
        "per call (1 CPU thread)"
    )
    if a.out_json:
        json.dump(
            {"bundle": a.bundle, "opt": opt, "task": task, "cells": cells, "episodes": res},
            open(a.out_json, "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
