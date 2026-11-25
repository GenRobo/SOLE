"""Label model: the foothold affordance A, the probability that a G1 foot placed at a spot holds, fitted to foot drops.

Inputs, all in the sole's yaw frame:
  * a 7 x 4 patch (``PATCH``) of terrain heights around the foot centre, relative to ``z_ref``, the ground the robot
    stands on (pelvis height minus ``NOMINAL_PELVIS`` at run time, the stance point's ground in the foot drops);
  * touchdown conditions ``(vx, vy, vz, roll, pitch, mu)``: foot-centre velocity, sole tilt and friction.

The policy reads the affordance label A* of a nominal touchdown (``nominal_affordance``) for its stance hazard and
touchdown terminations, the encoder learns to predict it from sensor scans, and the terrain generator uses it to keep
tiles that can be crossed (``sole.terrain.crossable``). The drops come from ``sole.affordance.foot_drops``.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from sole.policy.networks import mlp, run_mlp

# 7 x 4 points, 4 cm apart along the foot and across it, cover the sole with a margin
_px = torch.linspace(-0.12, 0.12, 7)
_py = torch.tensor([-0.06, -0.02, 0.02, 0.06])
PATCH = torch.stack(torch.meshgrid(_px, _py, indexing="ij"), -1).reshape(-1, 2)
PATCH_N = PATCH.shape[0]
PATCH_SHAPE = (len(_px), len(_py))  # PATCH's index = along * 4 + across (the across axis last: flip(-1) mirrors y)
_PATCH: dict = {}
COND_DIM = 6
# range of the drops' touchdown conditions (FootDropSim._conditions); stance feet are clamped into it
COND_LO = (-0.2, -0.2, -0.6, -0.15, -0.15, 0.3)
COND_HI = (0.5, 0.2, -0.05, 0.15, 0.15, 1.2)
NOMINAL_PELVIS = 0.75  # pelvis height above the stance ground when walking [m]
NOMINAL_COND = (0.15, 0.0, -0.3, 0.0, 0.0, 0.6)  # touchdown used for nominal labels (mu is not observed)
# patch heights are clamped to +-PATCH_CLAMP here and to the model's own patch_clamp inside it
PATCH_CLAMP = 1.0
# patches are read from the height map blurred by this much (HeightMap.blurred), in the drops and at run time: with
# 4 cm patch spacing a sharp step edge would change A, and give it a gradient, only while a patch point crosses the
# edge's 2.5 cm cell
PATCH_BLUR = 0.02
# stance hazard = clamp((HAZARD_SAFE - logit) / HAZARD_RANGE, 0, 1): free above A ~ 0.88, 1 below A ~ 0.0025. A hinge
# on the logit rather than 1 - A, whose gradient vanishes once the model is confident a spot is bad
HAZARD_SAFE = 2.0
HAZARD_RANGE = 8.0
LABELS = ("stable", "slip", "tip", "unsupported")


def patch_xy(xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """World xy of the patch points around foot centres ``xy`` (..., 2) with yaw (...) -> (..., PATCH_N, 2)."""
    c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
    P = _PATCH.get(str(xy.device))
    if P is None:  # one copy per device: a host-to-device copy on every call could not sit in a CUDA graph
        P = _PATCH[str(xy.device)] = PATCH.to(xy.device)
    return xy[..., None, :] + torch.stack((c * P[:, 0] - s * P[:, 1], s * P[:, 0] + c * P[:, 1]), -1)


def patch_features(heights, xy: torch.Tensor, yaw: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
    """Patch heights relative to ``z_ref`` (...) -> (..., PATCH_N). ``heights``: callable world xy (..., 2) -> (...)
    (a HeightMap, or the encoder's map)."""
    return (heights(patch_xy(xy, yaw)) - z_ref[..., None]).clamp(-PATCH_CLAMP, PATCH_CLAMP)


_NOMINAL: dict = {}  # NOMINAL_COND per device, made once (a host-to-device copy on every call otherwise)


def nominal_cond(shape, device) -> torch.Tensor:
    """NOMINAL_COND expanded to (*shape, COND_DIM)."""
    t = _NOMINAL.get(str(device))
    if t is None:
        t = _NOMINAL[str(device)] = torch.tensor(NOMINAL_COND, device=device)
    return t.expand(*shape, COND_DIM)


class LabelModel(nn.Module):
    """logit P(the foot holds | patch, touchdown conditions): an MLP on the 28 patch heights and 6 conditions."""

    def __init__(self, hidden=(128, 128, 64), patch_clamp: float = 0.5):
        super().__init__()
        self.net = mlp(PATCH_N + COND_DIM, list(hidden), 1)
        # fixed input scaling: heights in 10 cm, velocities in m/s, angles in 0.1 rad, friction centred
        self.register_buffer(
            "scale", torch.cat((torch.full((PATCH_N,), 10.0), torch.tensor([2.0, 2.0, 2.0, 10.0, 10.0, 2.0])))
        )
        self.register_buffer("shift", torch.cat((torch.zeros(PATCH_N), torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.75]))))
        # marginal friction (scripts/train_label_model.py): friction is not observable on the robot, so the model is
        # trained with it held at NOMINAL_COND[5] and ignores its friction input. A buffer so that policy checkpoints
        # carry it, mirrored in a plain bool for torch.compile
        self.register_buffer("marginal", torch.tensor(False))
        self.marginal_mu = False
        # the patch range the model was trained on (state dicts without it: 0.5 m)
        self.register_buffer("patch_clamp", torch.tensor(float(patch_clamp)))

    def forward(self, patch: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if self.marginal_mu:
            cond = torch.cat((cond[..., :5], torch.full_like(cond[..., 5:], NOMINAL_COND[5])), -1)
        patch = torch.minimum(torch.maximum(patch, -self.patch_clamp), self.patch_clamp)
        x = (torch.cat((patch, cond), -1) - self.shift) * self.scale
        return run_mlp(self.net, x).squeeze(-1)

    def prob(self, patch: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """The affordance A in [0, 1]."""
        return torch.sigmoid(self(patch, cond))


def marginal_mu_of(path: str) -> bool | None:
    """Whether the label-model file at ``path`` was trained with marginal friction (None if the file is not here)."""
    return (
        bool(torch.load(path, map_location="cpu").get("marginal_mu", False)) if path and os.path.exists(path) else None
    )


def load_label_model(src, device: str, marginal_mu: bool | None = None) -> LabelModel:
    """A frozen LabelModel from a file written by scripts/train_label_model.py, or from a state dict (policy
    checkpoints store one). A state dict without the ``marginal`` buffer takes ``marginal_mu`` (e.g. marginal_mu_of
    the run's label-model file); without that either, the friction input is used as given."""
    if isinstance(src, str):
        ck = torch.load(src, map_location=device)
        sd, flag = ck["model"], bool(ck.get("marginal_mu", False))
    else:
        sd, flag = src, bool(src["marginal"]) if "marginal" in src else bool(marginal_mu)
    m = LabelModel().to(device)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"marginal", "patch_clamp"}, (missing, unexpected)
    m.marginal.fill_(flag)
    m.marginal_mu = flag
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def nominal_affordance(
    model: LabelModel, heights, xy: torch.Tensor, yaw: torch.Tensor, z_ref: torch.Tensor
) -> torch.Tensor:
    """A at world points ``xy`` (..., 2) for a nominal touchdown with sole yaw ``yaw`` (...) -> (...)."""
    f = patch_features(heights, xy, yaw, z_ref)
    return model.prob(f, nominal_cond(f.shape[:-1], f.device))
