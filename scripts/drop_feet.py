"""Simulate foot drops (sole.affordance.foot_drops) on one terrain and save them for the label model and the encoder.

Writes OUT (.npz: the label model's inputs and labels, the drop sites, terrain kinds; see FootDropSim.drop) and
OUT with .hm.pt in place of .npz (the terrain's height map, which the encoder renders scans of). The released label
model uses 16 files: --terrain_set realistic and complex_only, seeds 1000-1007, 500k drops each
(sole/affordance/README.md).
Use terrain seeds other than the policy's, so the label model is checked on terrain it never saw.

Usage: .venv/bin/python scripts/drop_feet.py --terrain_set realistic --seed 1000 --out data/drops/realistic_s1000.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

# columns per terrain set: every kind gets columns in proportion to its share
SET_COLS = {"realistic": 26, "complex_only": 19}

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--drops", type=int, default=500_000)
parser.add_argument("--batch", type=int, default=8192, help="drops simulated in parallel")
parser.add_argument("--seed", type=int, default=1000, help="terrain and sampling seed")
parser.add_argument(
    "--terrain_set",
    default="realistic",
    choices=list(SET_COLS),
    help="realistic: 12 basic kinds, complex_only: 9 complex kinds",
)
parser.add_argument("--terrain_rows", type=int, default=10, help="difficulty levels")
parser.add_argument("--terrain_cols", type=int, default=0, help="0: the set's own column count (SET_COLS)")
parser.add_argument("--hscale", type=float, default=0.025, help="terrain grid [m]")
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sole.affordance.foot_drops import OUT_KEYS, FootDropSim  # noqa: E402
from sole.affordance.label_model import LABELS  # noqa: E402
from sole.policy.sim import make_sim  # noqa: E402
from sole.terrain.terrain import TERRAIN_SETS  # noqa: E402

torch.manual_seed(args.seed)
sim_cfg = make_sim(args.device, args.hscale)
with launch_simulation(sim_cfg, args):
    cols = args.terrain_cols or SET_COLS[args.terrain_set]
    props = dict(TERRAIN_SETS[args.terrain_set])
    sim = FootDropSim(sim_cfg, args.batch, args.hscale, props, args.seed, num_rows=args.terrain_rows, num_cols=cols)
    print(f"sole {sim.sole}, {args.terrain_set}: {args.terrain_rows} x {cols} tiles", flush=True)
    out = {k: [] for k in OUT_KEYS}
    n_bad, t0 = 0, time.time()
    while sum(len(x) for x in out["label"]) < args.drops:
        b = sim.drop()
        ok = b["finite"]
        n_bad += int((~ok).sum())
        for k in out:
            out[k].append(b[k][ok].cpu().numpy())
        done = sum(len(x) for x in out["label"])
        if len(out["label"]) % 10 == 1:
            rates = np.bincount(np.concatenate(out["label"]), minlength=4) / done
            print(
                f"{done} drops, {time.time() - t0:.0f} s, " + " ".join(f"{n} {r:.3f}" for n, r in zip(LABELS, rates)),
                flush=True,
            )
    data = {k: np.concatenate(v)[: args.drops] for k, v in out.items()}
    data["kind_names"] = np.array(sim.kind_names)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **data)
    hm = sim.hm
    torch.save({"h": hm.h.cpu(), "x0": float(hm.x0), "y0": float(hm.y0), "dx": float(hm.dx), "dy": float(hm.dy)},
               args.out.replace(".npz", ".hm.pt"))  # fmt: skip
    rates = np.bincount(data["label"], minlength=4) / len(data["label"])
    print(
        f"wrote {args.out}: {len(data['label'])} drops ({n_bad} non-finite dropped), "
        + " ".join(f"{n} {r:.3f}" for n, r in zip(LABELS, rates))
    )
    for k, name in enumerate(sim.kind_names):
        m = data["kind"] == k
        if m.any():
            print(
                f"  {name:16s} n={m.sum():7d} "
                + " ".join(f"{n} {np.mean(data['label'][m] == i):.3f}" for i, n in enumerate(LABELS))
            )
