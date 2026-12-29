"""The landing cost and the evaluation's gait statistics (sole.policy.forces). forces_in_sim.py checks the forces
themselves in the simulator."""

import math

import pytest
import torch

from sole.policy.forces import FORCE_FREE, ForceEstimator, LandingStats, SwayStats, landing_cost


def test_landing_cost_starts_at_the_free_load_and_never_flattens():
    f = torch.tensor([[0.0, 1.0], [FORCE_FREE, FORCE_FREE], [2.2, 0.0], [8.0, 0.0]], requires_grad=True)
    c = landing_cost(f)
    assert torch.allclose(c, torch.tensor([0.0, 0.0, 0.5, 6.8**2 / 7.8]))
    c.sum().backward()
    assert (f.grad[:2] == 0).all() and f.grad[2, 0] == pytest.approx(0.75) and f.grad[3, 0] > 0.95


def test_estimator_loss_ignores_masked_rows():
    f, true = torch.tensor([[1.0, 0.0], [5.0, 5.0]]), torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    loss, curves = ForceEstimator.loss(f, true, torch.tensor([1.0, 0.0]))
    assert loss == 0 and curves[0] == 0 and curves[1] == 1


def test_landing_stats_take_each_landings_peak():
    s = LandingStats(4, 2, "cpu")
    F = torch.zeros(12, 4, 2)
    F[2, 0, 0], F[4, 0, 0], F[9, 0, 0] = 1.0, 3.0, 9.0  # robot 0 lands at step 2: peak 3 within 0.1 s, 9 is later
    F[3, 2, 1] = 2.0  # robot 2 (the second group) lands at step 3
    for t in range(12):
        td = torch.zeros(4, 2, dtype=torch.bool)
        td[0, 0], td[2, 1] = t == 2, t == 3
        s.add(F[t], td, torch.ones(4, 29), torch.ones(4, dtype=torch.bool))
    a, b = s.summary(0), s.summary(1)
    assert a["landings"] == b["landings"] == 1 and a["qdd_rms"] == pytest.approx(1.0)
    assert a["force_p50"] == pytest.approx(3.0, abs=0.03) and b["force_p50"] == pytest.approx(2.0, abs=0.03)


def test_sway_stats_read_a_rolling_torso():
    """A torso rolling with a 10 deg amplitude on a still pelvis: roll std 10 / sqrt(2) deg, no pitch."""
    N, T, dt, A, period = 4, 400, 0.02, math.radians(10.0), 1.0
    s = SwayStats(N, N, "cpu", torch.tensor([0, 1]), torch.tensor([2]), torch.zeros(29))
    q = torch.zeros(N, 29)
    q[:, 0] = 0.1  # the waist's joints 0.1 and 0 rad from the default: 0.05 rad on average
    for t in range(T):
        a = A * math.sin(2 * math.pi * t * dt / period)
        c, sn = math.cos(a), math.sin(a)
        Rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -sn], [0.0, sn, c]]).expand(N, 3, 3)
        s.add(torch.eye(3).expand(N, 3, 3), Rx, q, torch.ones(N, dtype=torch.bool), dt)
    x = s.summary(0)
    assert x["torso_roll_std"] == pytest.approx(10.0 / math.sqrt(2), abs=0.05) and x["torso_pitch_std"] < 1e-3
    assert x["torso_rate_rms"] == pytest.approx(A * 2 * math.pi / period / math.sqrt(2), rel=0.01)
    assert x["waist_dev"] == pytest.approx(math.degrees(0.05), abs=1e-3) and x["arm_dev"] < 1e-6
