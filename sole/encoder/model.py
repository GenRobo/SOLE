"""The SOLE encoder network: raw LiDAR and depth points to a robot-centric map of terrain height, its uncertainty and
the foothold affordance A.

Each scan's points are counted in 5 cm height bins per grid cell (``VoxelEncoder``), the bins as channels. A ConvGRU
memory keeps the ground the upside-down MID-360 saw on the way in, however long ago: before each scan it is moved into
the new scan's frame by the ego-motion the network estimates itself (``MotionHead``, from the gyro's turn and the
scans; the robot has no position estimate). A U-Net decodes the memory to per-cell features, and 1 x 1 heads
(``AffordanceHead``) read height, its log-variance and the affordance logit for a planned touchdown and sole yaw.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import sole.terrain.terrain as terrain
from sole.encoder.grid import CELL, GRID, GRID_X0, GRID_Y0, H_CLAMP, NX, NY
from sole.encoder.sensors import DEPTH_RES

# touchdown conditions the robot knows when it plans a step (the label model's conditions minus friction, which is not
# observable: the label model is trained with friction averaged over)
TD_DIM = 5
TD_SCALE = (2.0, 2.0, 2.0, 10.0, 10.0)  # the label model's input scaling
# the affordance for a sole turned by these yaws from the map's heading; together they cover every yaw (A repeats every
# pi: the 7 x 4 patch is nearly symmetric front to back; ``yaw_interp``). One value per cell cannot hold a beam that is
# safe along it and unsafe across it.
S_YAWS = (-math.pi / 4, 0.0, math.pi / 4, math.pi / 2)
MOTION_SCALE = (0.05, 0.05, 0.02, 0.05)  # [m, m, rad, m]: the MotionHead's output units


def check_encoder_layout(a: dict, path: str = "") -> None:
    """Raise if an encoder checkpoint's training args ``a`` record a map grid origin other than this code's."""
    if a.get("grid_x0", -1.6) != GRID_X0:
        raise ValueError(
            f"{path or 'encoder checkpoint'}: trained on a map grid from x = {a.get('grid_x0', -1.6)} m, "
            f"this one starts at {GRID_X0} m"
        )


def check_encoder_sensors(a: dict, path: str = "") -> None:
    """Raise if an encoder checkpoint's training args ``a`` record a sensor model this code does not simulate: the LiDAR
    pattern must be the recorded MID-360's, and no calibrated sensor model (``sensor_cal``)."""
    if a.get("pattern") != "mid360" or a.get("sensor_cal"):
        raise ValueError(
            f"{path or 'encoder checkpoint'}: trained on LiDAR pattern {a.get('pattern')!r}, sensor model "
            f"{a.get('sensor_cal') or 'original'!r}; this code simulates the MID-360 pattern, original model"
        )


_SURFACE_WARNED: set = set()


def check_encoder_surface(a: dict, path: str = "") -> None:
    """Print once per checkpoint when the scans are about to be ray-cast on another terrain surface (terrain.INTERP:
    bilinear / tri) than the encoder was trained on (train_encoder --terrain_interp). Not an error: the released
    encoders, trained on the bilinear surface, score the same on tri."""
    trained = a.get("terrain_interp") or "bilinear"
    if trained != terrain.INTERP and path not in _SURFACE_WARNED:
        _SURFACE_WARNED.add(path)
        print(
            f"[encoder] {path or 'encoder'}: trained on the {trained} terrain surface, "
            f"its scans now ray-cast on {terrain.INTERP}",
            flush=True,
        )


def depth_res_of(a: dict) -> tuple[int, int]:
    """The D435 rays per frame (W, H) an encoder was trained with (its training args)."""
    r = a.get("depth_res") or DEPTH_RES
    return (int(r[0]), int(r[1]))


class VoxelEncoder(nn.Module):
    """Log point counts in ``dz`` height bins over H_CLAMP, the bins as channels (2D CNN over x, y). Both sensors'
    points share the bins."""

    split = False  # LiDAR and depth points in the same bins (the deployed runtime relies on it)

    def __init__(self, dz: float = 0.05):
        super().__init__()
        self.dz = dz
        self.nz = int(round((H_CLAMP[1] - H_CLAMP[0]) / dz))
        self.out_ch = self.nz

    def forward(self, P: dict) -> torch.Tensor:
        """``P``: lifted points (sensors.lift_points) -> (B, nz, NX, NY)."""
        iz = ((P["xyz"][:, 2] - H_CLAMP[0]) / self.dz).long().clamp(0, self.nz - 1)
        v = torch.zeros(P["B"] * NX * NY * self.nz, device=iz.device).index_add_(
            0, P["cell"] * self.nz + iz, torch.ones_like(P["age"])
        )
        return torch.log1p(v).view(P["B"], NX, NY, self.nz).permute(0, 3, 1, 2)


def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.GroupNorm(8, o),
        nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1),
        nn.GroupNorm(8, o),
        nn.ReLU(),
    )


class UNet(nn.Module):
    """One level per width in ``w`` (each halves the grid); modules e1.., u.. (checkpoint keys)."""

    def __init__(self, cin: int, cout: int = 2, w=(32, 64, 128)):
        super().__init__()
        self.levels = len(w)
        for i in range(self.levels):
            setattr(self, f"e{i + 1}", _block(cin if i == 0 else w[i - 1], w[i]))
        for i in range(self.levels - 1, 0, -1):
            setattr(self, f"u{i}", _block(w[i] + w[i - 1], w[i - 1]))
        self.out = nn.Conv2d(w[0], cout, 1)

    def forward(self, x):
        e = [self.e1(x)]
        for i in range(2, self.levels + 1):
            e.append(getattr(self, f"e{i}")(F.max_pool2d(e[-1], 2)))
        d = e[-1]
        for i in range(self.levels - 1, 0, -1):
            d = getattr(self, f"u{i}")(torch.cat((F.interpolate(d, size=e[i - 1].shape[-2:]), e[i - 1]), 1))
        return self.out(d)


class ConvGRU(nn.Module):
    def __init__(self, cin: int, ch: int):
        super().__init__()
        self.zr = nn.Conv2d(cin + ch, 2 * ch, 3, padding=1)
        self.n = nn.Conv2d(cin + ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        z, r = torch.sigmoid(self.zr(torch.cat((x, h), 1))).chunk(2, 1)
        n = torch.tanh(self.n(torch.cat((x, r * h), 1)))
        return (1 - z) * h + z * n


def warp_state(
    h: torch.Tensor, xy0: torch.Tensor, psi0: torch.Tensor, xy1: torch.Tensor, psi1: torch.Tensor
) -> torch.Tensor:
    """A grid map ``h`` (B, C, NX, NY) in the frame of pose (xy0 (B, 2), psi0 (B,)) resampled into the frame of pose
    (xy1, psi1); zeros where it has no data."""
    G = GRID.to(h.device)
    c1, s1 = psi1.cos()[:, None, None], psi1.sin()[:, None, None]
    w = (
        xy1[:, None, None]
        + torch.stack((c1 * G[..., 0] - s1 * G[..., 1], s1 * G[..., 0] + c1 * G[..., 1]), -1)
        - xy0[:, None, None]
    )
    c0, s0 = psi0.cos()[:, None, None], psi0.sin()[:, None, None]
    gx, gy = c0 * w[..., 0] + s0 * w[..., 1], -s0 * w[..., 0] + c0 * w[..., 1]
    g = torch.stack(((gy - GRID_Y0) / (NY * CELL) * 2 - 1, (gx - GRID_X0) / (NX * CELL) * 2 - 1), -1)
    return F.grid_sample(h, g, align_corners=False, padding_mode="zeros")


def warp_motion(h: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """A grid map ``h`` (B, C, NX, NY) in the frame of the previous scan, moved into the frame of a scan taken after the
    robot moved by ``d`` (B, >= 3): dx, dy in the previous scan's heading frame [m], dyaw [rad]."""
    z = torch.zeros_like(d[:, 0])
    return warp_state(h, torch.stack((z, z), -1), z, d[:, :2], d[:, 2])


def scan_motion(xy: torch.Tensor, psi: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Poses of a rig's scans (xy (B, F, 2), psi and stance z (B, F), newest first) -> the motion from scan t + 1 to
    scan t (B, F, 4) as warp_motion takes it, plus dz; the oldest scan's row is zero."""
    dxy = xy[:, :-1] - xy[:, 1:]
    c, s = psi[:, 1:].cos(), psi[:, 1:].sin()
    dpsi = torch.remainder(psi[:, :-1] - psi[:, 1:] + math.pi, 2 * math.pi) - math.pi
    d = torch.stack(
        (c * dxy[..., 0] + s * dxy[..., 1], -s * dxy[..., 0] + c * dxy[..., 1], dpsi, z[:, :-1] - z[:, 1:]), -1
    )
    return torch.cat((d, torch.zeros_like(d[:, :1])), 1)


class MotionHead(nn.Module):
    """How the robot moved since the previous scan, from its memory moved by the current guess and the new scan's point
    features: the guess (dx, dy, dyaw, dz, as scan_motion) plus a correction. The last layer starts at zero, so an
    untrained head returns its guess (the previous motion, turned by the gyro)."""

    def __init__(self, cin: int, w: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, w, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(2 * w, 4 * w, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.out = nn.Sequential(nn.Linear(4 * w + 4, 64), nn.ReLU(), nn.Linear(64, 4))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.register_buffer("scale", torch.tensor(MOTION_SCALE))

    def forward(self, h: torch.Tensor, e: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        f = self.net(torch.cat((warp_motion(h, d), e), 1))
        return d + self.out(torch.cat((f, d / self.scale), -1)) * self.scale


class RecurrentTrunk(nn.Module):
    """Voxel counts of each scan into a ConvGRU memory (``ch`` channels) carried by the ego-motion it estimates
    (MotionHead), decoded by a U-Net (widths ``unet``) to ``c`` feature channels. The change of stance ground since the
    previous scan is an input plane."""

    def __init__(self, ch: int = 32, c: int = 32, unet=(32, 64, 128), dz: float = 0.05):
        super().__init__()
        self.ch = ch
        self.enc = VoxelEncoder(dz)
        self.inp = _block(self.enc.out_ch + 1, ch)
        self.gru = ConvGRU(ch, ch)
        self.dec = UNet(ch, c, unet)
        self.motion = MotionHead(ch + self.enc.out_ch)

    def init_state(self, B: int, device) -> torch.Tensor:
        return torch.zeros(B, self.ch, NX, NY, device=device)

    def points(self, P: dict) -> torch.Tensor:
        return self.enc(P)

    def inject(self, e: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
        return self.inp(torch.cat((e, (5 * dz)[:, None, None, None].expand(-1, 1, NX, NY)), 1))

    def carry(
        self, h: torch.Tensor, e: torch.Tensor, guess: torch.Tensor, iters: int = 2
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The memory ``h`` (previous scan's frame) in the frame of the new scan (point features ``e``), and the motion
        (B, 4) it was moved by, refined ``iters`` times from ``guess``."""
        d = guess
        for _ in range(iters):
            d = self.motion(h, e, d)
        return warp_motion(h, d), d

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return self.dec(h)


def yaw_interp(S4: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
    """The affordance at sole yaw ``rel`` (...) relative to the map's heading from the S_YAWS channels S4 (..., 4),
    linear and pi-periodic."""
    u = torch.remainder(rel - S_YAWS[0], math.pi) / (math.pi / 4)
    k0 = u.detach().floor().long().clamp(0, 3)
    t = (u - k0).unsqueeze(-1)
    s0, s1 = S4.gather(-1, k0.unsqueeze(-1)), S4.gather(-1, ((k0 + 1) % 4).unsqueeze(-1))
    return (s0 * (1 - t) + s1 * t).squeeze(-1)


class AffordanceHead(nn.Module):
    """Per-cell features (B, C, NX, NY) -> height [m], its log-variance [log m^2], and the affordance logit for a
    touchdown ``td`` (B, TD_DIM) (foot-centre velocity in the foot's yaw frame, sole roll / pitch) of a sole turned by
    ``yaw`` from the map's heading. 1 x 1 convolutions, so the same head reads features sampled at any query point."""

    def __init__(self, c: int = 32, hidden: int = 64):
        super().__init__()
        self.h = nn.Conv2d(c, 2, 1)
        self.s = nn.Sequential(
            nn.Conv2d(c + TD_DIM + 2, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, 1, 1),
        )
        self.register_buffer("td_scale", torch.tensor(TD_SCALE))

    def forward(self, f: torch.Tensor, td: torch.Tensor, yaw: torch.Tensor | None = None):
        """``yaw`` (B,): the sole's yaw relative to the map's heading (default 0). -> height (B, NX, NY) [m],
        log-variance, affordance logit."""
        hv = self.h(f)
        t = (td * self.td_scale)[:, :, None, None].expand(-1, -1, *f.shape[-2:])
        yaw = torch.zeros(f.shape[0], device=f.device) if yaw is None else yaw
        t = torch.cat((t, torch.stack((yaw.cos(), yaw.sin()), 1)[:, :, None, None].expand(-1, -1, *f.shape[-2:])), 1)
        return hv[:, 0] / 5.0, hv[:, 1] - 7.0, self.s(torch.cat((f, t), 1))[:, 0]


# what SoleEncoder builds; an encoder checkpoint's args must record these values (no voxel_split: False)
ARCH = {"trunk": "rnn", "encoder": "voxel", "motion": True, "yaw_cond": True, "voxel_split": False}


class SoleEncoder(nn.Module):
    """The recurrent trunk and the affordance head. Inputs are what the robot has: sensor points, the gyro's turn, its
    pelvis height and the touchdown it plans. ``width``: memory channels and U-Net base width; ``levels``: U-Net
    levels; ``voxel_dz`` [m]: the height bins."""

    def __init__(self, width: int = 32, levels: int = 3, voxel_dz: float = 0.05, c: int = 32):
        super().__init__()
        self.trunk = RecurrentTrunk(width, c, tuple(width * 2**i for i in range(levels)), voxel_dz)
        self.head = AffordanceHead(c)

    @staticmethod
    def from_args(a: dict) -> SoleEncoder:
        """The model an encoder's training args ``a`` describe (checkpoint ``args``; missing keys take their
        defaults)."""
        bad = {k: a.get(k) for k, v in ARCH.items() if a.get(k, v if k == "voxel_split" else None) != v}
        if bad or depth_res_of(a) != DEPTH_RES:
            raise ValueError(
                f"not a SOLE encoder layout ({ARCH}, depth_res {DEPTH_RES}): {bad or {'depth_res': depth_res_of(a)}}"
            )
        return SoleEncoder(a.get("width", 32), a.get("unet_levels", 3), a.get("voxel_dz", 0.05))


def recurrent_sequence(tr: RecurrentTrunk, P: dict, rig: dict, out) -> tuple[list, torch.Tensor]:
    """The trunk ``tr`` over all scans of ``rig`` (B, F, newest first; ``P``: lift_points(..., flat_rig(rig)), every
    scan in its own frame), oldest scan first from an empty memory, carried from scan to scan by the motion it
    predicts from its guess: the last motion, turned by the gyro (``dpsi_imu``; without an IMU the last turn). ->
    [(t, features (B, C, NX, NY)) for the scans t in ``out``, oldest first], and the error (B, F - 1, 4) of the
    motion the memory was carried by, oldest first (scan_motion). online.encode_scan is its one-scan step."""
    B, Fr = rig["p"].shape[:2]
    dev = rig["p"].device
    d_true = scan_motion(rig["p"][..., :2], rig["psi"], rig["p"][..., 2])
    h, res, err = tr.init_state(B, dev), [], []
    e = tr.points(P).view(B, Fr, -1, NX, NY)
    d = torch.zeros(B, 4, device=dev)
    for t in range(Fr - 1, -1, -1):
        if t < Fr - 1:
            turn = rig["dpsi_imu"][:, t] if "dpsi_imu" in rig else d[:, 2]
            h, d = tr.carry(h, e[:, t], torch.cat((d[:, :2], turn[:, None], d[:, 3:]), -1))
            err.append(d - d_true[:, t])
        h = tr.gru(tr.inject(e[:, t], d[:, 3]), h)
        if t in out:
            res.append((t, tr.decode(h)))
    return res, (torch.stack(err, 1) if err else torch.zeros(B, 0, 4, device=dev))
