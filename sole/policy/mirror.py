"""Mirrored starts: left-right symmetry augmentation of the policy update (the hardware fine-tune).

Watch Your Step and AME-2 (rsl_rl PPO) concatenate every minibatch with its left-right mirrored copy. Our learner has no
stored actions to mirror: it backpropagates the return through the frozen dynamics model from replay starts. The analog
is to imagine from mirrored copies of the starts in a mirrored world.

The mirrored world is the whole world reflected across the vertical plane y = 0 (any vertical plane is a symmetry; the
policy reads robot-frame quantities only). For a mirrored start:
  * the robot state: p_y -> -p_y, R -> M R M (M = diag(1, -1, 1); quaternion (w, x, y, z) -> (w, -x, y, -z)),
    v -> M v, the world angular velocity (a pseudovector) -> -M w; joints by joint_mirror (left <-> right, roll and
    yaw negated);
  * the command (vx, vy, psi*) -> (vx, -vy, -psi*); the contexts xi (friction, 29 joint offsets, torso CoM offset) and
    xi2 (29 kp scales, kd scale, torso mass, delay) with their joints permuted and the CoM's y negated; the previous
    actions;
    the history the observations are rebuilt from (the proprioception comes out mirrored exactly); each foot's step-lead
    memory swaps feet;
  * the encoder map at the start (heights, sigma and affordance at S_YAWS = (-45, 0, 45, 90) deg relative to the map's
    heading, and their blurs): its lateral axis flipped (the crop is symmetric and grid_sample with align_corners=False
    reflects exactly), its pose (x, -y, -psi), the affordance's yaw channels (-45, 0, 45, 90) -> (45, 0, -45, 90). The
    mirror of A(+90) is A(-90), which the encoder does not output; it is A(+90) itself, the sole turned by 180 deg. The
    affordance is read as pi-periodic in yaw, so within the policy's own inputs the reflection is exact;
  * every true-terrain lookup imagination makes (heights, the label model's patches, the tile maps of the touchdown rule
    and the step-lead term, pit rims) reads the original terrain at (x, -y): YFlipped, swapped into the LocoMDP by
    ``MirrorWorld`` for the policy update only. Exact for any interpolation (the "tri" surface's diagonals are not
    mirror-symmetric, so a flipped copy of the height field would not be);
  * the labels: the label model is not mirror-symmetric itself, so a mirrored robot's label model reads its patch and
    touchdown conditions mirrored back (LocoMDP.foot_logit) and every label of a mirrored step equals the original's.
The simulator stays unmirrored; the dynamics model and the critic are evaluated (and the critic fitted) on the mirrored
states, which the robot's symmetry makes as likely as the originals.
"""

from __future__ import annotations

import contextlib

import torch

from sole.robot.g1 import G1_JOINT_NAMES

S_PERM = [2, 1, 0, 3]  # the encoder's affordance yaws (-45, 0, 45, 90) -> the mirror's channel of each
# true-terrain lookups of a LocoMDP (attributes) that imagination reads, wrapped by MirrorWorld
WRAPPED = ("hm", "hm_stab", "unsafe_skip", "pit", "lead_tiles")
_JM: dict = {}
_SGN13: dict = {}


def joint_mirror(names: list[str] = G1_JOINT_NAMES) -> tuple[list[int], list[float]]:
    """(perm, sign) of the mirrored robot's joints: mirrored[i] = sign[i] * x[perm[i]] (left <-> right; roll and yaw
    joints change sign). The default pose is mirror-symmetric, so q - default mirrors as q does."""
    idx = {n: i for i, n in enumerate(names)}
    perm, sign = [], []
    for n in names:
        partner = n.replace("left_", "\0").replace("right_", "left_").replace("\0", "right_")
        perm.append(idx[partner])
        sign.append(-1.0 if ("_roll_" in n or "_yaw_" in n) else 1.0)
    return perm, sign


def _jm(device) -> tuple[torch.Tensor, torch.Tensor]:
    t = _JM.get(str(device))
    if t is None:  # once per device (no host copy inside a CUDA graph)
        p, s = joint_mirror()
        t = _JM[str(device)] = (torch.tensor(p, device=device), torch.tensor(s, device=device))
    return t


def joints(x: torch.Tensor, sign: bool = True) -> torch.Tensor:
    """(..., 29) joint values (positions, velocities, actions, offsets) of the mirrored robot; ``sign`` False: gain
    scales (no sign change)."""
    p, s = _jm(x.device)
    return x[..., p] * s if sign else x[..., p]


def flat_state(x: torch.Tensor) -> torch.Tensor:
    """mdp.flatten_state's (..., 71): p, quaternion (w, x, y, z), v, w (world), q, qd."""
    s = _SGN13.get(str(x.device))
    if s is None:
        s = _SGN13[str(x.device)] = torch.tensor(
            [1, -1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=torch.float32, device=x.device
        )
    return torch.cat((x[..., :13] * s, joints(x[..., 13:42]), joints(x[..., 42:71])), -1)


def xi(x: torch.Tensor) -> torch.Tensor:
    """Simulation context (..., 33): friction, joint offsets (29), torso CoM offset (3, torso frame)."""
    return torch.cat((x[..., :1], joints(x[..., 1:30]), x[..., 30:31], -x[..., 31:32], x[..., 32:33]), -1)


def xi2(x: torch.Tensor) -> torch.Tensor:
    """Sim2real context (..., 32): kp scales (29), kd scale, torso added mass, delay."""
    return torch.cat((joints(x[..., :29], sign=False), x[..., 29:]), -1)


def cmd(c: torch.Tensor) -> torch.Tensor:
    """(vx, vy, psi*) -> (vx, -vy, -psi*)."""
    return torch.stack((c[..., 0], -c[..., 1], -c[..., 2]), -1)


def _sel(flip: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.where(flip.view(-1, *([1] * (a.dim() - 1))), a, b)


# replay-start fields (ReplayBuffer.sample_starts and the trainer's extras) and what mirrors them; None: unchanged
# (indices, map bookkeeping, scalars)
START_FIELDS = {
    "s": flat_state,
    "a_prev": joints,
    "a_prev2": joints,
    "xi": xi,
    "xi2": xi2,
    "cmd": cmd,
    "map_pose": lambda m: torch.stack((m[..., 0], -m[..., 1], -m[..., 2], m[..., 3]), -1),
    "lead_mem": lambda x: x.flip(-1),
    "lead_ok": lambda x: x.flip(-1),
    "map_slot": None,
    "map_gen": None,
    "sig_scale": None,
    "map_age": None,
    "map_lat": None,
    "age": None,
    "env": None,
}
HIST_FIELDS = {"s": flat_state, "a_prev": joints, "xi": xi}


def starts(s: dict, h: dict, flip: torch.Tensor) -> tuple[dict, dict]:
    """The replay starts ``s`` and their history ``h`` with the starts ``flip`` (B,) bool mirrored, and s["ysign"] (B,)
    = -1 there (+1 elsewhere)."""
    unknown = set(s) - set(START_FIELDS)
    assert not unknown, f"mirrored starts: no mirror for the start fields {sorted(unknown)}"
    assert set(h) <= set(HIST_FIELDS), sorted(set(h) - set(HIST_FIELDS))
    ms = {k: v if START_FIELDS[k] is None else _sel(flip, START_FIELDS[k](v), v) for k, v in s.items()}
    mh = {k: _sel(flip, HIST_FIELDS[k](v), v) for k, v in h.items()}
    ms["ysign"] = torch.where(flip, -1.0, 1.0)
    return ms, mh


def _lat(flip, x):
    return _sel(flip, x.flip(-1), x)


def _smap(flip, x):
    return _sel(flip, x.flip(-1)[:, S_PERM] if x.dim() == 4 else x.flip(-1), x)


def maps(pm: tuple, flip: torch.Tensor, n_mu: int) -> tuple:
    """The trainer's start maps (mu, A, xy, psi, zr, sig, *n_mu height blurs, *affordance blurs) of the mirrored
    starts."""
    mu, S, xy, psi, zr, sig = pm[:6]
    out = [
        _lat(flip, mu),
        _smap(flip, S),
        _sel(flip, xy * torch.tensor([1.0, -1.0], device=xy.device), xy),
        torch.where(flip, -psi, psi),
        zr,
        None if sig is None else _lat(flip, sig),
    ]
    out += [_lat(flip, x) for x in pm[6 : 6 + n_mu]] + [_smap(flip, x) for x in pm[6 + n_mu :]]
    return tuple(out)


class YFlipped:
    """A height-field-like lookup (HeightMap, tile and pit maps) read at (x, ysign * y): ``ysign`` (B,), one per robot
    along the lookups' first dimension (-1: that robot's world is the reflected one)."""

    def __init__(self, base, ysign: torch.Tensor):
        self.base, self.ysign = base, ysign

    def _xy(self, xy: torch.Tensor) -> torch.Tensor:
        assert xy.shape[0] == self.ysign.shape[0], (tuple(xy.shape), tuple(self.ysign.shape))
        s = self.ysign.view(-1, *([1] * (xy.dim() - 2))).to(xy.dtype)
        return torch.stack((xy[..., 0], xy[..., 1] * s), -1)

    def __call__(self, xy: torch.Tensor) -> torch.Tensor:
        return self.base(self._xy(xy))

    def nearest(self, xy: torch.Tensor) -> torch.Tensor:
        return self.base.nearest(self._xy(xy))

    def __getattr__(self, n):
        return getattr(self.base, n)


class MirrorWorld:
    """``with MirrorWorld(mdp, B, device)(ysign):`` the LocoMDP's true-terrain lookups (WRAPPED) read the reflected
    world for the robots with ysign -1, and its label model reads their patches mirrored back (mdp.ysign). One
    persistent ysign buffer and wrapper set (the compiled imagination and the learner's CUDA graph see the same objects
    at every call)."""

    def __init__(self, mdp, B: int, device):
        self.mdp, self.ysign = mdp, torch.ones(B, device=device)
        self.wrap: dict = {}

    def _wrapper(self, key: str, base):
        w = self.wrap.get(key)
        if w is None or w.base is not base:
            w = self.wrap[key] = YFlipped(base, self.ysign)
        return w

    @contextlib.contextmanager
    def __call__(self, ysign: torch.Tensor):
        m = self.mdp
        self.ysign.copy_(ysign)
        saved = {k: getattr(m, k, None) for k in WRAPPED}
        try:
            for k, v in saved.items():
                if v is not None:
                    setattr(m, k, self._wrapper(k, v))
            m.ysign = self.ysign
            yield
        finally:
            for k, v in saved.items():
                if v is not None:
                    setattr(m, k, v)
            m.ysign = None


def alternate(B: int, device) -> torch.Tensor:
    """(B,) bool: every other start (odd indices). The buffer draws starts uniformly, so this is a random half."""
    return torch.arange(B, device=device) % 2 == 1
