"""Networks of the policy trainer: the dynamics model (SuperMimic's world model), the policy, the query head and the critic.

Adapted from supermimic_vibed (MIT, see third_party/supermimic_vibed_LICENSE). The world model is SuperMimic's
deterministic predictor of frame-local state increments; its input vector is assembled by the caller (invariant state,
action, simulation context and terrain features, `sole.policy.inputs.wm_inputs`), so the terrain enters as context and is
never predicted.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from sole.utils.rotations import mm, mv, so3_exp, so3_log, yaw_mat

NUM_J = 29

# bf16 autocast for the MLP matmuls only (state integration, kinematics and rewards stay fp32). The trainer sets it;
# evaluation on the CPU and the ONNX export leave it at None (fp32).
AMP_DTYPE: torch.dtype | None = None


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class RunningNorm(nn.Module):
    """Running mean and variance of the inputs, updated without gradients and frozen after ``max_count`` samples."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        """Pool the finite rows of ``x`` (..., dim) into the statistics (Chan et al.'s parallel combination).

        Runs without a host sync and in place, since the trainer's CUDA graphs read these buffers: non-finite rows (and
        rows passed as NaN) are weighted out, and a batch without finite rows, or a normalizer past ``max_count``,
        leaves the statistics unchanged.
        """
        x = x.reshape(-1, x.shape[-1]).float()
        ok = torch.isfinite(x).all(-1)
        n = ok.sum().float()
        x = torch.where(ok[:, None], x, 0.0)
        m = x.sum(0) / n.clamp(min=1)
        v = (torch.where(ok[:, None], x - m, 0.0) ** 2).sum(0) / n.clamp(min=1)
        tot = self.count + n
        delta = m - self.mean
        go = (self.count < self.max_count) & (n > 0)
        self.mean.copy_(torch.where(go, self.mean + delta * n / tot, self.mean))
        self.var.copy_(
            torch.where(go, (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot, self.var)
        )
        self.count.copy_(torch.where(go, tot, self.count))

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


WM_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, context, terrain), predicting frame-local state increments."""

    def __init__(self, in_dim: int, hidden=(2048, 2048, 2048)):
        super().__init__()
        self.in_dim = in_dim
        self.net = mlp(in_dim, list(hidden), WM_OUT, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(in_dim)
        self.out_norm = RunningNorm(WM_OUT, eps=1e-4)

    @staticmethod
    def increments(S, S1):
        """Frame-local increments of every part of the state: the regression targets."""
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (mv(H.transpose(-1, -2), p1 - p), so3_log(mm(Rt, R1)), mv(Rt, v1 - v), mv(Rt, w1 - w), q1 - q, qd1 - qd), -1
        )

    def update_norms(self, S, S1, ok):
        self.out_norm.update(self.increments(S, S1)[ok])

    def err_std(self):
        return self.out_norm.std()

    def step(self, S, x):
        """The next state from state ``S`` and its assembled input features ``x``."""
        p, R, v, w, q, qd = S
        y = run_mlp(self.net, self.in_norm(x))
        d = y * self.out_norm.std() + self.out_norm.mean
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        return p + mv(H, dp), mm(R, so3_exp(dth)), v + mv(R, dv), w + mv(R, dw), q + dq, qd + dqd

    @staticmethod
    def state_error(S_hat, S):
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (mv(H.transpose(-1, -2), ph - p), so3_log(mm(Rt, Rh)), mv(Rt, vh - v), mv(Rt, wh - w), qh - q, qdh - qd), -1
        )


class Policy(nn.Module):
    """a = dec(tanh(enc(g)), o_{t-9:t}): deterministic. The goal g holds the command and the terrain readings."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        hist: int = 10,
        z_dim: int = 32,
        enc_hidden=(512, 256),
        dec_hidden=(1024, 512, 256),
    ):
        super().__init__()
        self.hist = hist
        self.enc = mlp(goal_dim, list(enc_hidden), z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, list(dec_hidden), NUM_J)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))
        o = self.obs_norm(obs_hist).flatten(-2)
        return run_mlp(self.dec, torch.cat((z, o), -1))


class QueryHead(nn.Module):
    """K lookup points (heading frame, relative to the pelvis) from proprioception, the command and a coarse height map.

    ``extra`` inputs follow the map (the map's age).
    """

    def __init__(
        self,
        obs_dim: int,
        hist: int,
        k: int,
        x_range=(-0.4, 1.2),
        y_range=(-0.6, 0.6),
        hidden=(256, 128),
        map_dim: int = 0,
        extra: int = 0,
    ):
        super().__init__()
        self.k, self.map_dim, self.extra = k, map_dim, extra
        if map_dim:
            hidden = (512, 256, 128)
        self.net = mlp(obs_dim * hist + 3 + map_dim + extra, list(hidden), 2 * k)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            self.net[-1].bias.uniform_(-1.0, 1.0)  # spread the initial lookups over the box
        self.register_buffer("lo", torch.tensor([x_range[0], y_range[0]]))
        self.register_buffer("hi", torch.tensor([x_range[1], y_range[1]]))
        self.obs_norm = RunningNorm(obs_dim)

    def pre(
        self,
        obs_hist: torch.Tensor,
        cmd_obs: torch.Tensor,
        hmap: torch.Tensor | None = None,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Coordinates before the squash (..., k, 2); ``squash`` maps them into the box."""
        parts = [self.obs_norm(obs_hist).flatten(-2), cmd_obs]
        parts += ([hmap] if self.map_dim else []) + ([extra] if self.extra else [])
        x = torch.cat(parts, -1)
        return run_mlp(self.net, x).view(*x.shape[:-1], self.k, 2)

    def squash(self, pre: torch.Tensor) -> torch.Tensor:
        return self.lo + (torch.tanh(pre) + 1) * 0.5 * (self.hi - self.lo)

    def forward(
        self,
        obs_hist: torch.Tensor,
        cmd_obs: torch.Tensor,
        hmap: torch.Tensor | None = None,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.squash(self.pre(obs_hist, cmd_obs, hmap, extra))


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden=(512, 256, 128)):
        super().__init__()
        self.net = mlp(in_dim, list(hidden), 1, layer_norm=True)
        # never frozen: the critic sees (H + 1) x batch states per update, so a 2e8 cap would freeze it within ~1.5k
        # policy updates, while the curriculum still holds most robots on easy terrain
        self.norm = RunningNorm(in_dim, max_count=float("inf"))

    def forward(self, x):
        return run_mlp(self.net, self.norm(x)).squeeze(-1)
