"""OnlinePerception on the CPU: maps of flat ground, the ring the replay buffer reads back, and what it refuses."""

import pytest
import torch
from encoder_fixtures import released_encoder

from sole.encoder.online import CX, CY, H_Q, OnlinePerception, PerceivedMap, quantize_map
from sole.encoder.sensors import rot_rpy


def test_quantize_map():
    mu, S = torch.linspace(-1.2, 1.2, 101)[None, :, None].expand(1, 101, 3), torch.rand(1, 4, 101, 3)
    qm, qS = quantize_map(mu, S, True)
    assert torch.allclose(qm / H_Q, (qm / H_Q).round(), atol=1e-4) and qm.abs().max() <= 127 * H_Q + 1e-6
    assert torch.allclose(qS * 15, (qS * 15).round(), atol=1e-5)


def test_perceived_map_edges():
    m = PerceivedMap(
        torch.full((1, CX, CY), 0.1),
        torch.full((1, 4, CX, CY), 0.9),
        torch.zeros(1, 2),
        torch.zeros(1),
        torch.zeros(1),
        torch.full((1, CX, CY), 0.03),
    )
    q = torch.tensor([[[0.5, 0.0], [5.0, 0.0]]])
    assert torch.allclose(m(q), torch.tensor([[0.1, 0.0]]))  # beyond the edge: the stance level
    assert torch.allclose(m.safety(q, torch.zeros(1, 2)), torch.tensor([[0.9, 0.5]]))
    assert torch.equal(m.covered(q), torch.tensor([[1.0, 0.0]]))
    assert torch.allclose(m.uncertainty(q), torch.tensor([[0.03, 0.5]]))


@pytest.mark.parametrize("latency", [(0, 0), (1, 8)])
def test_maps_of_flat_ground(flat, latency):
    N = 3
    perc = OnlinePerception(released_encoder("sole"), N, 20, "cpu", 5, 0, sigma=True, latency=latency)
    psi = torch.tensor([0.0, 1.0, -2.0])
    p = torch.tensor([[0.0, 0.0, 0.75], [0.5, -0.5, 0.75], [-0.5, 0.3, 0.75]])
    R = rot_rpy(torch.zeros(N), torch.full((N,), 0.1), psi)
    for t in range(11):
        perc.step(flat, p, R, psi, torch.full((N,), t == 0))
    assert perc.mu.shape == (N, CX, CY) and perc.S.shape == (N, 4, CX, CY) and perc.sig.shape == (N, CX, CY)
    assert (perc.count >= 3).all() and (perc.vis_count >= 1).all()
    near = perc.mu[:, 10:40, 15:35]  # around the robot
    assert near.abs().mean() < 0.05
    if latency == (0, 0):  # the replay ring holds the map the policy sees
        m = perc.gather(perc.slots(), torch.arange(N), perc.pose)
        assert torch.equal(m.mu, perc.mu) and torch.equal(m.S, perc.S) and torch.equal(m.sig, perc.sig)
        assert perc.gather_valid(perc.slots(), torch.arange(N), perc.gens()).all()


def test_refuses_removed_options():
    with pytest.raises(AssertionError):
        OnlinePerception("unused.pt", 2, 10, "cpu", odo_jumps=True)
    with pytest.raises(AssertionError):
        OnlinePerception("unused.pt", 2, 10, "cpu", reg="est")
