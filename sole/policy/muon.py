"""Muon that a CUDA graph can capture: the optimizer of the hidden weight matrices of the policy and the dynamics model
(scripts/train_policy.py; ``--adam`` trains them with Adam, as in the paper).

torch.optim.Muon's maths (Nesterov momentum, five Newton-Schulz steps in bfloat16, the ``match_rms_adamw`` learning
rate 0.2 sqrt(max(rows, cols)) lr), with what the learner's graphs need, as fused Adam has them (adam_step):
- the learning rate may be a 0-d tensor (Graphed sets one while capturing and refreshes it before every replay);
- ``found_inf`` (1.0: the gradient norm was not finite) skips the step without a host sync: the parameters and the
  momentum stay as they were.
torch's Muon takes a float learning rate (``param.add_(update, alpha=-lr)``), so it ran eagerly, outside the graphs.
"""

from __future__ import annotations

import math

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)  # torch.optim._muon's DEFAULT_A, B, C


def orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """torch.optim._muon._zeropower_via_newtonschulz: ~U V^T of g = U S V^T, in bfloat16."""
    a, b, c = NS_COEFFS
    x = g.bfloat16()
    tall = g.size(0) > g.size(1)
    if tall:
        x = x.T
    x = x / x.norm().clamp(min=eps)
    for _ in range(steps):
        gram = x @ x.T
        x = torch.addmm(x, torch.addmm(gram, gram, gram, beta=b, alpha=c), x, beta=a)
    return x.T if tall else x


class Muon(torch.optim.Optimizer):
    """Muon on 2-D weights; ``found_inf`` as in adam_step."""

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.95, nesterov: bool = True, weight_decay: float = 0.0,
                 ns_steps: int = 5, eps: float = 1e-7):  # fmt: skip
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay,
                                      ns_steps=ns_steps, eps=eps))  # fmt: skip
        for g in self.param_groups:
            for p in g["params"]:
                assert p.ndim == 2, f"Muon trains matrices, not {tuple(p.shape)}"
        self.found_inf: torch.Tensor | None = None

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        take = None if self.found_inf is None else self.found_inf == 0
        for g in self.param_groups:
            lr, mu = g["lr"], g["momentum"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p)
                buf = st["momentum_buffer"]
                new = buf.lerp(p.grad, 1 - mu)
                upd = orthogonalize(p.grad.lerp(new, mu) if g["nesterov"] else new, g["ns_steps"], g["eps"])
                delta = upd.to(p.dtype) * (lr * 0.2 * math.sqrt(max(p.shape)))
                if g["weight_decay"]:
                    delta = delta + p * (lr * g["weight_decay"])
                if take is None:
                    buf.copy_(new)
                    p.sub_(delta)
                else:  # a skipped step: the non-finite gradient reaches neither the momentum nor the weights
                    buf.copy_(torch.where(take, new, buf))
                    p.sub_(torch.where(take, delta, torch.zeros_like(delta)))


def muon_step(opt: Muon | None, gn: torch.Tensor | None):
    """adam_step's twin: ``opt.step()`` unless the gradient norm ``gn`` is non-finite, without a host sync."""
    if opt is None:
        return
    opt.found_inf = None if gn is None else (~torch.isfinite(gn)).float()
    opt.step()


def hidden_matrices(*mlps: torch.nn.Module) -> list[torch.nn.Parameter]:
    """The weights Muon trains: each MLP's Linear weights but its first and last layer's (they read the inputs and write
    the outputs; with the biases and norms, they stay with Adam)."""
    out = []
    for m in mlps:
        out += [x.weight for x in [y for y in m if isinstance(y, torch.nn.Linear)][1:-1]]
    return out
