"""The task a policy trains on, built from a run's args: the rewards and falls (LocoRewardCfg), the query head's map,
the terrain (kinds, tile scale, crossable tiles), the simulator and its domain randomization, and the training-only
touchdown rule. The trainer builds its LocoSim and LocoMDP here and saves ``resolved`` (the configuration actually
built) with every checkpoint.

Args are a dict of the trainer's flags (a checkpoint's ``args``). A setting missing from them takes its default here.
Settings of options this release does not implement must be at their off value (``check``).
"""

from __future__ import annotations

import dataclasses

import torch

from sole.policy.mdp import LocoMDP, LocoRewardCfg, head_grid
from sole.terrain.terrain import TERRAIN_SETS, HeightMap, set_interp

# the default of every setting read here (the trainer's flag defaults; its recipes set their own values)
DEFAULTS = {
    # rewards and falls (LocoRewardCfg)
    "w_lin_vel": 1.0,
    "w_yaw_rate": 0.5,
    "w_hazard": -1.0,
    "yaw_gate": False,
    "track_cmd_heading": False,
    "feet_close_2d": False,
    "w_posture_hip": -0.5,
    "w_posture_upper": -0.2,
    "feet_min_dist": 0.14,
    "term_pit_mask": False,
    "term_unsafe_skip": "",
    "w_joint_reg": 0.0,
    "w_body_acc": 0.0,
    "w_contact_force": 0.0,
    "smooth_log": False,
    "w_torso_sway": 0.0,
    "w_waist_l1": 0.0,
    "w_arm_l1": 0.0,
    "upper_log": False,
    # the training-only touchdown rule (LocoSim.falls, unsafe_threshold)
    "term_unsafe": 0.0,
    "term_unsafe_ramp": "",
    # terrain
    "terrain_set": "base",
    "hscale": 0.025,
    "tile_mix": 0.0,
    "crossable": False,
    "stability": "",
    "stairs_max": 0.0,
    "terrain_rows": 10,
    "terrain_cols": 12,
    "seed": 0,
    # simulator, randomization, commands
    "nconmax": 192,
    "gamma": 0.99,
    "sim2real": False,
    "vx_min": -0.3,
    "vy_max": 0.3,
    # terrain lookups
    "terrain_interp": "bilinear",
}
REWARD_KEYS = (
    "w_lin_vel",
    "w_yaw_rate",
    "w_hazard",
    "yaw_gate",
    "track_cmd_heading",
    "feet_close_2d",
    "w_posture_hip",
    "w_posture_upper",
    "feet_min_dist",
    "term_pit_mask",
    "term_unsafe_skip",
    "w_joint_reg",
    "w_body_acc",
    "w_contact_force",
    "smooth_log",
    "w_torso_sway",
    "w_waist_l1",
    "w_arm_l1",
    "upper_log",
)
# options this release does not implement: if a run's args have them, they must hold these (off) values
UNSUPPORTED = {
    # rewards
    "w_target": 0.0,
    "hazard_reach": 0.0,
    "w_safe_dist": 0.0,
    "safe_dist_ahead": False,
    "w_pull": 0.0,
    "pull_grad_only": False,
    "hazard_soft": False,
    "w_sole": 0.0,
    "vel_loose": False,
    "w_stride": 0.0,
    "stride_event": False,
    "ahead_rule": False,
    "w_angmom": 0.0,
    "w_vposture": 0.0,
    "upper_gate": 0.0,
    "td_exp": False,
    "term_prior": "",
    # commands and sensors
    "p_rate_cmd": 0.0,
    "cmd_frame_clip": False,
    "cmd_vel_robot": False,
    "imu_bias_deg": 0.0,
    "ankle_effort_scale": 1.0,
    "perception": "none",
    # terrain
    "kinds": "",
    "gap_wide_max": 0.0,
    "max_init_level": 0,
    "map_back": 0.6,
    "q_map_cell": 0.0,
    # simulator and randomization
    "mujoco_contacts": False,
    "cone": "elliptic",
    "delay_mode": "blend",
    "s2r_mode": "full",
    "s2r_scale": 1.0,
    "s2r_parts": "kp,kd,mass,delay,push",
    # tile sampler
    "terrain_sampler": "sgs",
    "sgs_floor": 0.0,
    "sgs_graded": False,
    "sgs_cell_window": 0.0,
    "sgs_relax": 0.0,
    "sgs_no_warmup": False,
    "rand_starts": 0.0,
    # terrain lookups
    "hm_res": 0.0,
    "terrain_grad_blur": 0.0,
    "terrain_grad": "bilinear",
    "no_terrain_slope": "",
}


def get(a: dict, k: str):
    """Setting ``k`` of the args ``a`` (its default if ``a`` lacks it)."""
    return a.get(k, DEFAULTS[k])


def check(a: dict) -> None:
    """Refuse args that ask for an option this release does not implement (UNSUPPORTED)."""
    bad = {k: a[k] for k, off in UNSUPPORTED.items() if k in a and a[k] != off}
    if bad:
        raise ValueError(f"unsupported settings (supported: {[f'{k}={UNSUPPORTED[k]!r}' for k in bad]}): {bad}")


def reward_cfg(a: dict) -> LocoRewardCfg:
    """The rewards and falls: the flags of the same names, the other LocoRewardCfg fields at their defaults."""
    return LocoRewardCfg(**{k: get(a, k) for k in REWARD_KEYS})


UNSAFE_START = 0.2  # term_unsafe_ramp's first threshold: only clearly void ground ends episodes at first


def unsafe_threshold(a: dict, it: int) -> float | None:
    """The touchdown rule's threshold at training iteration ``it`` (LocoSim.term_unsafe; None: no such rule). With
    ``term_unsafe_ramp`` "A,B": UNSAFE_START until iteration A, then linearly to ``term_unsafe`` at B. Not part of
    reward_cfg: evaluations build their falls from that and never see it."""
    thr = get(a, "term_unsafe")
    if not thr:
        return None
    if not get(a, "term_unsafe_ramp"):
        return thr
    lo, hi = (int(x) for x in a["term_unsafe_ramp"].split(","))
    start = min(UNSAFE_START, thr)
    return start + (thr - start) * min(1.0, max(0.0, (it - lo) / max(hi - lo, 1)))


def mdp_factory(a: dict, kin, grid: torch.Tensor | None = None):
    """LocoSim's ``make_mdp``: a LocoMDP with ``a``'s rewards on the simulator's height map, its query head reading the
    map points ``grid`` (default head_grid(a))."""
    check(a)
    grid = head_grid(a) if grid is None else grid

    def make_mdp(hm, default_q, kp, kd, alpha, effort):
        mdp = LocoMDP(kin, hm, default_q, kp, kd, alpha, effort, reward_cfg(a))
        mdp.head_grid = grid.to(mdp.map_grid.device)
        return mdp

    return make_mdp


def proportions(a: dict) -> dict[str, float]:
    """The terrain kinds and their column shares (terrain_set)."""
    return dict(TERRAIN_SETS[get(a, "terrain_set")])


def terrain_kw(a: dict) -> dict:
    """terrain_generator_cfg's settings beyond the grid: crossable tiles, the stairs' risers, the tile mix."""
    assert not get(a, "crossable") or get(a, "stability"), "crossable tiles need the label model (stability)"
    kw = {"crossable_prior": a["stability"] if get(a, "crossable") else "", "stairs_max": get(a, "stairs_max")}
    if get(a, "tile_mix"):
        kw["tile_mix"] = a["tile_mix"]
    return kw


def sim_kwargs(a: dict) -> dict:
    """sole.policy.sim.make_sim's settings after the device."""
    return {"nconmax": get(a, "nconmax")}


def env_kwargs(a: dict) -> dict:
    """LocoSim's settings after the simulator, the robot count and make_mdp."""
    check(a)
    return {
        "gamma": get(a, "gamma"),
        "hscale": get(a, "hscale"),
        "proportions": proportions(a),
        "sim2real": get(a, "sim2real"),
        "seed": get(a, "seed"),
        "num_rows": get(a, "terrain_rows"),
        "num_cols": get(a, "terrain_cols"),
        "terrain_kw": terrain_kw(a),
        "cmd_vx": (get(a, "vx_min"), 1.0),
        "cmd_vy": get(a, "vy_max"),
    }


def apply_interp(a: dict) -> str:
    """terrain_interp for the whole process (terrain.INTERP), before the simulator is built: its terrain checks
    (crossable tiles) already look up heights. "tri": every lookup on the simulator's own surface."""
    mode = get(a, "terrain_interp")
    set_interp(mode)
    if mode != "bilinear":
        print(f"terrain lookups interpolate as the simulator's heightfield ({mode})", flush=True)
    return mode


def terrain_lookups(a: dict, mdp: LocoMDP, hm: HeightMap) -> None:
    """The MDP's lookups read the simulator's own height map ``hm``; refuses args that ask for other lookups."""
    check(a)
    assert mdp.hm is hm, "the MDP's lookups read the simulator's height map"


def resolved(a: dict, mdp: LocoMDP | None = None) -> dict:
    """The configuration built from ``a`` (JSON-able), for checkpoints: rewards and falls (``mdp``'s own if given), the
    query head's map, make_sim's and LocoSim's settings, and the touchdown rule."""
    cfg = mdp.cfg if mdp is not None else reward_cfg(a)
    out = {
        "reward": dataclasses.asdict(cfg),
        "head_grid": {"points": int(head_grid(a).shape[0])},
        "sim": sim_kwargs(a),
        "env": {k: list(v) if isinstance(v, tuple) else v for k, v in env_kwargs(a).items()},
        "lookups": {"terrain_interp": get(a, "terrain_interp")},
    }
    if get(a, "term_unsafe"):  # the training-only touchdown rule (unsafe_threshold), not a fall rule of the evaluations
        out["term_unsafe"] = {
            "threshold": get(a, "term_unsafe"),
            "ramp": get(a, "term_unsafe_ramp"),
            "start": UNSAFE_START,
            "imag_only": bool(a.get("unsafe_imag_only", False)),
        }
    return out
