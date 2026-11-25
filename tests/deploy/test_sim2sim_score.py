"""The commanded-crossing score (sole.deploy.sim2sim_score) on scripted pelvis paths: the hold, the trial's end, falls
before / during / after the hold, the tile's rim, the line's lateral limit and the frozen decision. 600 steps of 0.02 s
(a 12 s trial), the command along +x unless stated, the tile's rim at 3.7 m. And CrossingScore (one robot, numpy)
against cmd_update / cmd_success (all robots, torch: scripts/evaluate.py's) on random walks.
"""

import math

import numpy as np
import torch

from sole.deploy.sim2sim_score import FALL, HELD, HOLDING, RIM, TIMEOUT, WALK, CrossingScore, cmd_success, cmd_update

T, DT, RIM_M = 600, 0.02, 3.7


def run(path, falls=(), spawn=(0.0, 0.0), yaw=0.0) -> CrossingScore:
    """Score a whole trial: path(t) -> pelvis (x, y) after step t, ``falls`` the steps the fall rule fires at."""
    sc = CrossingScore(spawn, yaw, T, DT, RIM_M)
    for t in range(T):
        sc.step(t, path(t), t in falls)
    return sc


def walk(v: float, x0: float = 0.0, y: float = 0.0, cap: float = 1e9):
    """Straight along +x at v m/s from x0 (capped at x0 + cap)."""
    return lambda t: (x0 + min(v * (t + 1) * DT, cap), y)


def test_hold_completes():
    # spawned 1 m behind the centre at 0.51 m/s: 3.5 m along at step 343, held at 393 (x = 3.02 m, short of the rim)
    sc = run(walk(0.51, x0=-1.0), spawn=(-1.0, 0.0))
    assert (sc.state, sc.t_cross, sc.t, sc.t_rim) == (HELD, 343, 393, -1) and sc.success
    sc = run(walk(0.2))  # 2.4 m in 12 s
    assert (sc.state, sc.t, sc.t_cross) == (TIMEOUT, T - 1, -1) and not sc.success


def test_last_step_crossing_is_no_success():
    """A crossing on the trial's last step has had no hold."""
    sc = run(lambda t: (3.5 if t == T - 1 else 0.0, 0.0))
    assert (sc.state, sc.t_cross, sc.t) == (TIMEOUT, T - 1, T - 1) and not sc.success
    # the boundary: a crossing at T - 51 is held at the last step (t_cross + 50 <= T - 1), at T - 50 not
    for tc, want in ((T - 51, HELD), (T - 50, TIMEOUT)):
        sc = run(lambda t, tc=tc: (3.5 if t >= tc else 0.0, 0.0))
        assert (sc.state, sc.t_cross, sc.success) == (want, tc, want == HELD), (tc, sc.state)


def test_falls():
    stay = lambda t: (3.5 if t >= 100 else 0.0, 0.0)  # noqa: E731  crosses at step 100 and stays
    sc = run(walk(0.51), falls={50})  # before the crossing
    assert (sc.state, sc.t, sc.t_cross) == (FALL, 50, -1) and not sc.success and sc.result()["fell"]
    sc = run(stay, falls={120})  # during the hold, inside the tile
    assert (sc.state, sc.t, sc.t_cross) == (FALL, 120, 100) and not sc.success
    sc = run(stay, falls={150})  # at the step the hold ends: excused
    assert (sc.state, sc.t) == (HELD, 150) and sc.success
    sc = run(stay, falls={100})  # at the crossing's step: the fall comes first
    assert (sc.state, sc.t, sc.t_cross) == (FALL, 100, -1)
    sc = run(stay, falls={300})  # long after the hold: decided at 150, the fall changes nothing
    assert (sc.state, sc.t) == (HELD, 150) and sc.success and not sc.result()["fell"]


def test_rim():
    """Leaving the tile after the crossing is no fall: a 1 s hold at 0.71 m/s ends 4.2 m out, past the rim (3.7 m) and
    the single tile's edge (4.0 m), where the sim2sim robot falls off."""
    sc = run(walk(0.71), falls={290})  # 3.5 m at step 246, the rim at 260, off the edge at 282
    assert (sc.state, sc.t_cross, sc.t_rim, sc.t) == (RIM, 246, 260, 260) and sc.success
    sc = run(walk(0.71, x0=0.3), spawn=(0.3, 0.0))  # spawned 0.3 m out: the rim (step 239) before the crossing (246)
    assert (sc.state, sc.t_rim, sc.t_cross, sc.t) == (RIM, 239, 246, 246) and sc.success
    sc = run(walk(0.71, x0=0.3), falls={243}, spawn=(0.3, 0.0))  # a fall between the two: on the rim, it does not count
    assert (sc.state, sc.t_rim, sc.t_cross, sc.t) == (RIM, 239, 246, 246) and sc.success
    sc = run(walk(0.71, x0=0.3), falls={235}, spawn=(0.3, 0.0))  # a fall before the rim counts
    assert (sc.state, sc.t) == (FALL, 235) and not sc.success
    sc = run(lambda t: (0.0, 3.7 if t >= 20 else 0.0))  # sideways to the rim: never crossed
    assert (sc.state, sc.t_rim, sc.t_cross) == (TIMEOUT, 20, -1) and not sc.success


def test_commanded_line():
    """3.5 m from the spawn is no crossing unless along the command and within 1 m of its line."""
    sc = run(lambda t: (0.0, min(0.71 * (t + 1) * DT, 3.6)))  # 3.5 m sideways
    assert (sc.state, sc.t_cross) == (TIMEOUT, -1) and sc.dist >= 3.5
    sc = run(walk(0.71, y=1.2, cap=3.55))  # along, 1.2 m off the line
    assert (sc.state, sc.t_cross) == (TIMEOUT, -1)
    sc = run(walk(0.71, y=0.95, cap=3.55))  # along, 0.95 m off the line
    assert (sc.state, sc.t_cross, sc.t) == (HELD, 246, 296)
    yaw = 0.7  # any heading: the line follows the command
    sc = run(lambda t: tuple(c * min(0.51 * (t + 1) * DT, 3.6) for c in (math.cos(yaw), math.sin(yaw))), yaw=yaw)
    assert (sc.state, sc.t_cross, sc.t) == (HELD, 343, 393)
    sc = run(walk(0.71), yaw=math.pi)  # walking away from the command: its rim, never a crossing
    assert sc.t_cross == -1 and sc.along == 0.0 and sc.state == TIMEOUT


def test_frozen():
    """Once decided, later steps (a video that keeps recording) change nothing, a fall included."""
    sc = run(walk(0.51, x0=-1.0), spawn=(-1.0, 0.0))
    before = (sc.state, sc.t, sc.along, sc.dist, sc.result())
    for t in range(T, T + 100):
        sc.step(t, (float("nan"), 0.0), True)
    assert (sc.state, sc.t, sc.along, sc.dist, sc.result()) == before
    sc = CrossingScore((0.0, 0.0), 0.0, T, DT, RIM_M)
    assert sc.state == WALK and not sc.decided
    sc.step(0, (3.5, 0.0), False)
    assert sc.state == HOLDING and not sc.decided
    sc.step(1, (float("nan"), float("nan")), True)  # a non-finite state: a fall, xy unread
    assert sc.state == FALL and sc.decided and sc.result()["fell"]


def test_batched_rule_agrees():
    """CrossingScore (one robot, numpy) gives cmd_update / cmd_success's verdict (all robots, torch) on random walks
    that wander, fall at random, cross and reach the rim in either order."""
    n, rng = 400, np.random.default_rng(0)
    yaw = rng.uniform(-math.pi, math.pi, n)
    u = torch.tensor(np.stack((np.cos(yaw), np.sin(yaw)), -1))
    spawn = torch.tensor(rng.uniform(-0.3, 0.3, (n, 2)))
    centre = torch.zeros(n, 2, dtype=torch.float64)
    speed = rng.uniform(0.4, 0.9, n)
    drift = rng.normal(0, 0.15, n)
    falls = rng.random((T, n)) < 0.004
    z = lambda dt: torch.zeros(n, dtype=dt)  # noqa: E731
    st = [z(torch.bool), z(torch.bool), z(torch.bool), torch.full((n,), -1), z(torch.bool), torch.full((n,), -1)]
    scores = [CrossingScore(spawn[i].tolist(), float(yaw[i]), T, DT, RIM_M) for i in range(n)]
    for t in range(T):
        along = torch.tensor(speed * (t + 1) * DT)
        xy = (
            spawn
            + u * along[:, None]
            + torch.stack((-u[:, 1], u[:, 0]), -1) * torch.tensor(drift * (t + 1) * DT)[:, None]
        )
        st = list(cmd_update(torch, t, xy, torch.tensor(falls[t]), spawn, u, centre, RIM_M, 50, *st))
        for i in range(n):
            scores[i].step(t, xy[i].tolist(), bool(falls[t, i]))
    ok = cmd_success(st[2], st[1], st[4], st[3], T, 50)
    assert torch.equal(ok, torch.tensor([s.success for s in scores]))
    assert 0 < int(ok.sum()) < n and int(st[4].sum()) > 0
