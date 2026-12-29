"""Muon (sole.policy.muon): torch.optim.Muon's step, and the skip on a non-finite gradient."""

import pytest
import torch

from sole.policy.muon import Muon, hidden_matrices, muon_step
from sole.policy.networks import mlp


def test_hidden_matrices_leaves_first_and_last_layer():
    net = mlp(5, [8, 6, 4], 3)
    assert [tuple(w.shape) for w in hidden_matrices(net)] == [(6, 8), (4, 6)]


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="this torch has no Muon")
def test_same_steps_as_torch():
    torch.manual_seed(0)
    w = torch.randn(16, 8)
    a, b = torch.nn.Parameter(w.clone()), torch.nn.Parameter(w.clone())
    ours = Muon([a], lr=1e-2)
    ref = torch.optim.Muon([b], lr=1e-2, momentum=0.95, nesterov=True, weight_decay=0.0, adjust_lr_fn="match_rms_adamw")
    for _ in range(4):
        g = torch.randn_like(w)
        a.grad, b.grad = g.clone(), g.clone()
        muon_step(ours, g.norm())
        ref.step()
    assert torch.allclose(a, b, atol=1e-5)


def test_non_finite_gradient_changes_nothing():
    p = torch.nn.Parameter(torch.randn(6, 4))
    opt = Muon([p], lr=1e-2)
    p.grad = torch.randn_like(p)
    muon_step(opt, p.grad.norm())
    w, m = p.detach().clone(), opt.state[p]["momentum_buffer"].clone()
    p.grad = torch.full_like(p, float("nan"))
    muon_step(opt, p.grad.norm())
    assert torch.equal(p, w) and torch.equal(opt.state[p]["momentum_buffer"], m)
