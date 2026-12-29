"""Unit tests of the training environment's pure-torch parts: the MDP, the task built from args, the replay buffer and
the mirrored starts. CPU only, no simulator."""

from __future__ import annotations

import math

import pytest
import torch

import sole.policy.mdp as mdp
import sole.policy.mirror as mirror
import sole.policy.task as task
from sole.affordance.label_model import LabelModel
from sole.policy.replay import FIELDS, ReplayBuffer
from sole.robot.g1 import G1_JOINT_NAMES, _kd, _kp, action_scale, default_joint_pos_list, motor_of
from sole.robot.kinematics import G1Kinematics
from sole.terrain.terrain import HeightMap
from sole.utils.rotations import so3_exp

SOLE = {
    "w_lin_vel": 2.0,
    "w_yaw_rate": 1.0,
    "yaw_gate": True,
    "track_cmd_heading": True,
    "feet_close_2d": True,
    "w_posture_hip": -0.1,
    "term_unsafe_skip": "stairs_up,stairs_down,stairs_irregular,stairs_rand",
    "term_unsafe": 0.5,
    "term_unsafe_ramp": "2000,10000",
    "terrain_set": "complex",
    "tile_mix": 1.0,
    "crossable": True,
    "stability": "x.pt",
    "stairs_max": 0.26,
    "terrain_cols": 32,
    "nconmax": 384,
    "sim2real": True,
    "vx_min": 0.0,
    "vy_max": 0.0,
    "terrain_interp": "tri",
}


def _loco(cfg: dict) -> mdp.LocoMDP:
    kin = G1Kinematics("cpu")
    h = torch.zeros(161, 161)
    h[:, 100:] = 0.2  # a step at x = 1.5 m
    hm = HeightMap(h, -2.0, -2.0, 0.025, 0.025)
    q0 = torch.tensor(default_joint_pos_list())
    kp = torch.tensor([_kp(motor_of(n)[2]) for n in G1_JOINT_NAMES])
    kd = torch.tensor([_kd(motor_of(n)[2]) for n in G1_JOINT_NAMES])
    eff = torch.tensor([motor_of(n)[0] for n in G1_JOINT_NAMES])
    alpha = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES])
    return mdp.LocoMDP(kin, hm, q0, kp, kd, alpha, eff, task.reward_cfg(cfg))


@pytest.fixture(scope="module")
def loco():
    return _loco(SOLE)


def _standing(m: mdp.LocoMDP, B: int = 8):
    """Robots standing still in the default pose on the flat part, both feet on the ground."""
    p = torch.zeros(B, 3)
    p[:, 0] = torch.linspace(-1.5, 0.0, B)
    R = so3_exp(torch.zeros(B, 3))
    S = (p, R, torch.zeros(B, 3), torch.zeros(B, 3), m.default_q.expand(B, -1).clone(), torch.zeros(B, 29))
    low = m.geometry(S)["clear"].min(-1).values.min(-1).values
    p[:, 2] = p[:, 2] - low + 0.001
    return S


def test_standing_robot(loco):
    S = _standing(loco)
    g = loco.geometry(S)
    assert loco.foot_contact(g, soft=False).all()
    assert not loco.termination(S, g).any()
    cmd = torch.zeros(8, 3)
    a = torch.zeros(8, 29)
    xi = torch.zeros(8, mdp.XI_DIM)
    r, t = loco.reward(S, S, g, a, a, cmd, xi, terms=True)
    assert torch.isfinite(r).all() and set(t) >= {"lin", "yaw", "tau", "contact"}
    # standing as commanded: full tracking, heading held, nothing else much
    assert torch.allclose(t["lin"], torch.ones(8)) and torch.allclose(t["yaw"], torch.ones(8))
    assert (r <= loco.max_step_reward(loco.cfg) + 1e-6).all()


def test_label_shared(loco, monkeypatch):
    """The label computed once and handed to the hazard and to the unsafe touchdown: the same values and gradients."""
    torch.manual_seed(0)
    monkeypatch.setattr(loco, "stab", None), monkeypatch.setattr(loco, "hm_stab", None)
    loco.set_stability(LabelModel())
    S, a, cmd = _standing(loco), torch.randn(8, 29), torch.zeros(8, 3)
    xi, g0, thr = torch.zeros(8, mdp.XI_DIM), loco.geometry(S), torch.tensor(0.0)
    S = (S[0] + 0.02 * torch.rand(8, 3), S[1], torch.randn(8, 3), *S[3:])
    out = []
    for shared in (False, True):
        X = [x.clone().requires_grad_(True) for x in S]
        g = loco.geometry(X)
        fl = loco.foot_logit(X, g, xi) if shared else None
        r = loco.reward(S, X, g, a, a, cmd, xi, logit=fl)
        d = loco.soft_unsafe_touchdown(X, g0, g, xi, thr, logit=fl)
        td = torch.ones(8, 2, dtype=torch.bool)
        hard = loco.unsafe_touchdown(X, g, xi, td, 0.5, fl)
        grads = torch.autograd.grad(r.sum() + d.sum(), X, allow_unused=True)
        out.append([r, d, hard] + [torch.zeros(1) if x is None else x for x in grads])
    for x, y in zip(*out):
        assert torch.allclose(x.float(), y.float(), atol=1e-5, rtol=1e-4)


def test_upper_scale_is_the_upper_terms_share():
    """train_policy --upper_ramp: at 0 the reward without the upper-body terms, at a half half-way."""
    base = _loco({**SOLE})
    m = _loco({**SOLE, "w_torso_sway": -0.2, "w_waist_l1": -1.0, "w_arm_l1": -0.1})
    torch.manual_seed(0)
    p, R, v, w, q, qd = _standing(m)
    S = (p, R, v, 0.5 * torch.randn(8, 3), q + 0.2 * torch.randn(8, 29), torch.randn(8, 29))
    a, cmd, xi = torch.zeros(8, 29), torch.zeros(8, 3), torch.zeros(8, mdp.XI_DIM)
    r = lambda k: k.reward(S, S, k.geometry(S), a, a, cmd, xi)
    on, off = r(m), r(base)
    assert (on < off - 1e-6).all()
    m.upper_scale.fill_(0.0)
    assert torch.allclose(r(m), off, atol=1e-6)
    m.upper_scale.fill_(0.5)
    assert torch.allclose(r(m), (on + off) / 2, atol=1e-5)


def test_feature_sizes(loco):
    S = _standing(loco)
    g = loco.geometry(S)
    cmd, xi = torch.zeros(8, 3), torch.zeros(8, mdp.XI_DIM)
    assert loco.invariant(S, g).shape[-1] == mdp.INV_DIM
    assert loco.wm_terrain(S, g).shape[-1] == mdp.WM_TERRAIN_DIM
    assert loco.height_map(S).shape[-1] == mdp.MAP_DIM
    assert loco.proprio(S, torch.zeros(8, 29), xi).shape[-1] == mdp.PROPRIO_DIM
    assert mdp.critic_features(loco, S, g, cmd, mdp.normalize_xi(xi)).shape[-1] == mdp.CRITIC_DIM
    assert mdp.normalize_xi2(mdp.default_xi2(8, "cpu")).abs().max() == 1.0  # nominal: only the delay's -1


def test_falls_and_flatten(loco):
    S = _standing(loco)
    p, R, *rest = S
    low = (p - torch.tensor([0.0, 0.0, 0.5]), R, *rest)
    tilted = (p, so3_exp(torch.tensor([[1.5, 0.0, 0.0]]).expand(8, 3)), *rest)
    assert loco.termination_parts(low, loco.geometry(low))["height"].all()
    assert loco.termination_parts(tilted, loco.geometry(tilted))["tilt"].all()
    x = mdp.flatten_state(S)
    assert torch.allclose(mdp.flatten_state(mdp.unflatten_state(x)), x, atol=1e-6)


def test_head_grid_and_task():
    assert torch.equal(mdp.head_grid(SOLE), mdp.MAP_GRID)
    with pytest.raises(ValueError):
        mdp.head_grid({"map_back": 1.0})
    assert task.unsafe_threshold(SOLE, 0) == pytest.approx(0.2)
    assert task.unsafe_threshold(SOLE, 6000) == pytest.approx(0.35)
    assert task.unsafe_threshold(SOLE, 20000) == pytest.approx(0.5)
    assert task.unsafe_threshold({}, 100) is None
    kw = task.env_kwargs(SOLE)
    assert kw["cmd_vx"] == (0.0, 1.0) and len(kw["proportions"]) == 21 and kw["terrain_kw"]["tile_mix"] == 1.0
    with pytest.raises(ValueError):
        task.check({"w_pull": -1.0})
    assert task.resolved(SOLE)["term_unsafe"]["threshold"] == 0.5
    assert task.resolved({**SOLE, "unsafe_imag_only": True})["term_unsafe"]["imag_only"]


def test_replay_footholds():
    """Hand-made contacts: the left foot lands at steps 3 and 9, the right foot at 6; an episode ends at step 12."""
    T, N = 20, 1
    buf = ReplayBuffer(T, N, "cpu")
    for t in range(T):
        tr = {k: torch.zeros((N,) + ((s,) if isinstance(s, int) else s), dtype=d) for k, (s, d) in FIELDS.items()}
        tr["s"][:, 3] = 1.0  # identity rotation
        tr["s1"][:, 3] = 1.0
        tr["contact1"][:] = torch.tensor([[t not in (1, 2, 7, 8), t not in (4, 5)]])
        tr["foot1"][:] = torch.tensor([[[0.1 * t, 0.1], [0.1 * t, -0.1]]])
        tr["ep_step"][:] = t if t <= 12 else t - 13
        tr["done"][:] = t == 12
        buf.add(tr)
    out, valid = buf.hindsight_footholds(torch.tensor([0]), torch.tensor([0]), horizon=15, n_steps=2)
    assert valid.tolist() == [[[True, True], [True, False]]]
    # transition t produces the state after it: landings at transitions 3, 9 (left) and 6 (right)
    assert torch.allclose(out[0, :, 0, 0], torch.tensor([0.3, 0.9])) and math.isclose(
        float(out[0, 0, 1, 0]), 0.6, abs_tol=1e-6
    )
    w = buf.sample_windows(16, 4)
    assert w["mask"].shape == (16, 4) and ((w["mask"] == 0) | (w["mask"] == 1)).all()
    s, h = buf.sample_starts(8, 5)
    assert h["s"].shape == (8, 5, mdp.STATE_DIM) and "zeta" not in s


def test_mirror_involution(loco):
    p, s = mirror.joint_mirror()
    assert [p[i] for i in p] == list(range(29)) and all(s[i] == s[p[i]] for i in range(29))
    x = torch.randn(5, 71)
    assert torch.equal(mirror.flat_state(mirror.flat_state(x)), x)
    assert torch.equal(mirror.xi(mirror.xi(x[:, :33])), x[:, :33])
    # a mirrored robot standing at (x, y) on the mirrored terrain sees what the original sees at (x, -y)
    S = _standing(loco)
    mw = mirror.MirrorWorld(loco, 8, "cpu")
    xy = S[0][:, :2] + torch.tensor([0.0, 0.7])
    with mw(-torch.ones(8)):
        flipped = loco.hm(xy)
        assert loco.ysign is not None
    assert loco.ysign is None and isinstance(loco.hm, HeightMap)
    assert torch.equal(flipped, loco.hm(xy * torch.tensor([1.0, -1.0])))
