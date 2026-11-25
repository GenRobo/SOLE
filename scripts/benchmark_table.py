"""Success rates from benchmark results, as reported in the paper.

Reads what scripts/benchmark.sh writes for each run NAME (DIR/NAME_s{1,2}.json nominal, NAME_drlite_s*.json and
NAME_drfull_s*.json under the light and full domain randomization) and prints, in %:
    all      all 34 terrain kinds at levels 1, 3, 5, 7, 9 and 10, nominal / light DR / full DR
    held     the 13 kinds held out of training (nominal)
    hard     levels 9 and 10 of the 12 foothold-critical kinds (nominal)
The success of one robot is the commanded crossing: it crosses its tile along the commanded line without falling.

Example:
    python scripts/benchmark_table.py sole heights_only
"""

import argparse
import json
import os

HELD_OUT = {
    "ame_rough",
    "ame_boxes",
    "obstacles",
    "climb_up",
    "climb_down",
    "consecutive",
    "gaps_wide",
    "ame_pallets",
    "beam_balance",
    "ame_stones",
    "waves",
    "concentric_gaps",
    "pallets_wys",
}
FOOTHOLD_CRITICAL = {
    "stones",
    "stones_rand",
    "ame_stones",
    "rocks",
    "pallets_wys",
    "ame_pallets",
    "beams",
    "beam_balance",
    "slats",
    "climb_up",
    "climb_down",
    "hurdles",
}
HARDEST_LEVELS = {"L8", "L9"}  # levels 9 and 10 of 10 (the benchmark counts levels from 0)


def cells(root: str, name: str, dr: str) -> list[tuple[str, str, float]] | None:
    """(kind, level, success) of every benchmark cell of run ``name`` under DR set ``dr`` ("", "_drlite", "_drfull")."""
    out = []
    for seed in ("s1", "s2"):
        path = os.path.join(root, f"{name}{dr}_{seed}.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            for key, v in json.load(f)["cells"].items():
                kind, level = key.split("/")
                out.append((kind, level, v["success_cmd"]))
    return out


def percent(values: list[float]) -> float:
    return 100 * sum(values) / len(values) if values else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="run names given to scripts/benchmark.sh")
    ap.add_argument("--dir", default="runs/benchmark", help="where scripts/benchmark.sh wrote the results")
    a = ap.parse_args()
    print(f"{'run':24} {'all':>6} {'light':>6} {'full':>6} {'held':>6} {'hard':>6}")
    for name in a.names:
        nominal = cells(a.dir, name, "")
        if nominal is None:
            print(f"{name:24} no results in {a.dir}")
            continue
        dr = {d: cells(a.dir, name, d) for d in ("_drlite", "_drfull")}
        row = [percent([s for _, _, s in nominal])]
        row += [percent([s for _, _, s in dr[d]]) if dr[d] else float("nan") for d in ("_drlite", "_drfull")]
        row += [percent([s for k, _, s in nominal if k in HELD_OUT])]
        row += [percent([s for k, lv, s in nominal if k in FOOTHOLD_CRITICAL and lv in HARDEST_LEVELS])]
        print(f"{name:24} " + " ".join(f"{v:6.1f}" for v in row))


if __name__ == "__main__":
    main()
