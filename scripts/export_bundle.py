"""Export a trained policy and its SOLE encoder as a deployment bundle for the robot (sole.deploy.export).

Usage (from the repository root):
  .venv/bin/python scripts/export_bundle.py data/models/policy_sole_g1.pt --out deploy/sole_g1 \
      --perception data/models/encoder_sole.pt [--dump DUMP.npz]
DUMP: scripts/evaluate.py CKPT --per_cell 1 --levels 4 --seconds 3 --parity --perc_parity --perc_ideal \
      --perc_latency 0,0 --dump_deploy DUMP.npz --headless
The bundle then holds parity_cases.npz for onrobot/check_bundle.py.
"""

from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch  # noqa: E402

from sole.deploy.export import build_bundle  # noqa: E402


def main():
    torch.set_num_threads(8)  # the CPU parity pass would otherwise take every core of a machine that is training
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="the policy checkpoint")
    ap.add_argument("--out", required=True, help="the bundle's directory")
    ap.add_argument("--perception", default="", help="the encoder checkpoint (default: the run's --perception_model)")
    ap.add_argument(
        "--dump", default="", help="scripts/evaluate.py --dump_deploy output: parity cases for onrobot/check_bundle.py"
    )
    a = ap.parse_args()
    build_bundle(a.ckpt, a.out, a.perception, a.dump)


if __name__ == "__main__":
    main()
