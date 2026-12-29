"""The trainer's presets reproduce the arguments of the released runs (tests/data/released_runs.json).

Every argument of a released run must either be set to the same value by the preset, or belong to an option this code
no longer has, in which case the released run must have had it switched off.
"""

import json
import os

import pytest

RUNS = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "released_runs.json")))
# arguments that only shaped logging or a run's bookkeeping
LOG_ONLY = {
    "smooth_log",
    "upper_log",
    "gait_log",
    "mirror_check",
    "ckpt_every",
    "log_every",
    "gait_window",
    "compile",
    "iterations",
    "amp",
}
# options that had no effect in the released runs, whatever their value: map_noise and perc_ramp_iters act only on
# the true-terrain inputs (the encoder replaces them), imag_noise only with a likelihood-ratio term
INACTIVE = {"map_noise", "perc_ramp_iters", "imag_noise"}
# the old trainer's defaults of the arguments this code no longer has, as the released runs left them ("off")
OFF = (
    0,
    0.0,
    False,
    "",
    "none",
    None,
    "bilinear",
    "all",
    "true",
    "curriculum",
    192,
    0.1,
    0.2,
    1.0,
    64,
    75,
    2.0,
    0.03,
    0.5,
    0.15,
    3,
    1,
    10.0,
    0.4,
    1.2,
    0.35,
    "blend",
    "kp,kd,mass,delay,push",
)


@pytest.fixture(scope="module")
def parse():
    from sole.policy.config import parse_args

    return parse_args


@pytest.mark.parametrize("preset", list(RUNS))
def test_preset_matches_released_run(parse, preset):
    argv = ["--preset", preset] + (["--init", "runs/sole/ckpt_026000.pt"] if preset == "natural_gait" else [])
    new = vars(parse(argv))
    old = RUNS[preset]
    wrong = []
    for k, v in old.items():
        if k in LOG_ONLY or k in INACTIVE:
            continue
        if k == "lr_decay_iters":  # 0 means --iterations; the paper's run set it to its 26k iterations
            same = (new[k] or new["iterations"]) == (v or old["iterations"])
        elif k in new:
            same = new[k] == v
        else:  # an option this code no longer has: the released run must have had it off
            same = v in OFF
        if not same:
            wrong.append((k, new.get(k, "<removed>"), v))
    assert not wrong, wrong


def test_presets_optimizer_and_schedules(parse):
    assert parse([]).muon and not parse(["--adam"]).muon
    assert not parse(["--preset", "natural_gait"]).muon  # the released fine-tune goes on with an Adam run's optimizers
    a = parse(["--preset", "smooth"])
    assert a.unsafe_imag_only and a.term_unsafe == 0.5 and a.horizon == 48 and a.w_foot_force == -2.0
    assert not parse([]).unsafe_imag_only and parse([]).w_foot_force == 0.0
