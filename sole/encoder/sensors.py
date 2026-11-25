"""The G1's simulated head sensors: a Livox MID-360 LiDAR and a RealSense D435 depth camera on the torso, ray-cast
against the terrain heightfield, with the noise and artifact models the SOLE encoder is trained and run on.

The MID-360 is mounted upside down, so one scan never sees the ground within ~1 m of the robot: the near field (where
the next footholds are) comes only from earlier scans held in the encoder's memory, or from the depth camera. A LiDAR
scan is 20,000 consecutive rays of the recorded MID-360 pattern (data/sensors/mid360.npy, from Omni-Perception's
LiDAR simulator: Wang et al., CoRL 2025, github.com/aCodeDog/OmniPerception), as the pattern sweeps in 0.1 s.

Per robot and episode (``sensor_robot``): LiDAR range noise and dropout, the shoulders' shadow, mount errors, odometry
drift, the de-skew residual of the sweep, IMU and gyro biases, and stereo depth artifacts (``depth_artifacts``). Per
scan (``sensor_frames``): the arms' swing, which body pose hides which depth pixels, the depth frame's time-stamp error
and repeated frames. ``render_scans`` casts the scans; ``lift_points`` carries them into the map grid's frame as
odometry places them.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from sole.encoder.grid import CELL, GRID_X0, GRID_Y0, H_CLAMP, NX, NY
from sole.encoder.raycast import RANGE_MAX, raycast
from sole.paths import DATA_DIR
from sole.utils.rotations import so3_exp, so3_log

# mounts (URDF, relative to the pelvis at zero waist angles): the head sensors ride on the torso, which turns about the
# waist joints' point
WAIST = (-0.0039635, 0.0, 0.044)
LIDAR_POS = (-0.00368, 0.00003, 0.46018)  # mid360_link
LIDAR_PITCH = 0.04014
DEPTH_POS = (0.05366, 0.01753, 0.47387)  # d435_link
DEPTH_PITCH = 0.83078

SCAN_DT = 0.1  # [s] between scans (MID-360 at 10 Hz)
SCAN_RAYS = 20000  # MID-360 returns per 0.1 s sweep
LIDAR_RAYS = SCAN_RAYS  # rays cast per scan
LIDAR_NOISE = 0.02  # [m] range sigma
MID360_PATTERN = os.path.join(DATA_DIR, "sensors", "mid360.npy")  # 800k recorded (azimuth, elevation) [rad]
_pattern: dict = {}

DEPTH_FOV = (87.0, 58.0)  # [deg] horizontal, vertical
DEPTH_RES = (64, 40)  # rays per frame (W, H), a subsample of the stream
DEPTH_RANGE = (0.2, 4.0)  # [m]
DEPTH_STREAM_W = 480  # the G1's D435i streams 480 x 270 depth
DEPTH_BASELINE = 0.05  # [m] between the imagers; the right one sits at -y of the left (the depth frame)
DEPTH_F = DEPTH_STREAM_W / 2 / math.tan(math.radians(DEPTH_FOV[0] / 2))  # [px] focal length of the stream
DEPTH_FRAME_KEYS = ("lat", "repeat")  # per-frame entries of depth_artifacts

IMU_NOISE, IMU_SPIKE, IMU_SPIKE_P = (
    0.005,
    0.026,
    0.05,
)  # [rad] roll / pitch noise per scan; foot-impact spikes, their rate
GYRO_NOISE = 0.002  # [rad] error of the gyro's turn between two scans, on top of its bias
IMU_BIAS = 0.017  # [rad] per-robot roll / pitch bias range of the IMU
SENSOR_RENDER_KEYS = (
    "lidar_noise",
    "dropout",
    "lidar_err",
    "depth_err",
    "deskew",
)  # sensor_robot entries render_scans reads


def rot_rpy(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rz(yaw) Ry(pitch) Rx(roll) (URDF convention), (..., 3, 3)."""
    cr, sr, cp, sp, cy, sy = roll.cos(), roll.sin(), pitch.cos(), pitch.sin(), yaw.cos(), yaw.sin()
    return torch.stack(
        (
            torch.stack((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr), -1),
            torch.stack((sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr), -1),
            torch.stack((-sp, cp * sr, cp * cr), -1),
        ),
        -2,
    )


def uniform(shape, lo, hi, device, gen=None) -> torch.Tensor:
    """Uniform in [lo, hi)."""
    return lo + (hi - lo) * torch.rand(shape, device=device, generator=gen)


def maybe_uniform(shape, lo: float, hi: float, p: float, dev, gen=None) -> torch.Tensor:
    """Uniform in [lo, hi] with probability p, else 0."""
    return uniform(shape, lo, hi, dev, gen) * (torch.rand(shape, device=dev, generator=gen) < p).float()


# ---------------------------------------------------------------- per-robot and per-scan draws
_BODY_MASKS: dict = {}


def body_masks(dev) -> torch.Tensor:
    """D435 pixels the G1's own body hides (K poses, W*H) bool at DEPTH_RES, ray-cast from its meshes
    (scripts/setup/body_masks.py)."""
    key = str(dev)
    if key not in _BODY_MASKS:
        _BODY_MASKS[key] = torch.tensor(
            np.load(os.path.join(DATA_DIR, "sensors", "d435_body_masks.npz"))["masks"], device=dev
        )
    return _BODY_MASKS[key]


def imu_attitude_err(sr: dict, psi: torch.Tensor, gen=None) -> torch.Tensor:
    """The error (B, F, 3, 3), a world-frame rotation about the pelvis, of the IMU attitude the robot levels each scan's
    points with (sr: sensor_robot(imu=True); psi (B, F) the scans' headings): the robot's roll / pitch bias, noise per
    scan and in IMU_SPIKE_P of the scans a foot impact's spike. Yaw does not matter: the map is in the heading frame."""
    B, Fr = psi.shape
    e = sr["imu_bias"][:, None] + torch.randn(B, Fr, 2, device=psi.device, generator=gen) * IMU_NOISE
    spike = (torch.rand(B, Fr, device=psi.device, generator=gen) < IMU_SPIKE_P).float()
    e = e + spike[..., None] * torch.randn(B, Fr, 2, device=psi.device, generator=gen) * IMU_SPIKE
    z = torch.zeros_like(psi)
    Rz = rot_rpy(z, z, psi)
    return Rz @ rot_rpy(e[..., 0], e[..., 1], z) @ Rz.transpose(-1, -2)


def gyro_turn(sr: dict, dpsi: torch.Tensor, gen=None) -> torch.Tensor:
    """The gyro's yaw change over each SCAN_DT for true changes ``dpsi`` (B, ...): its per-robot bias and noise."""
    shp = (-1,) + (1,) * (dpsi.dim() - 1)
    return (
        dpsi
        + sr["gyro_bias"].view(shp) * SCAN_DT
        + torch.randn(dpsi.shape, device=dpsi.device, generator=gen) * GYRO_NOISE
    )


def sensor_robot(
    B: int,
    dev,
    gen=None,
    broad: bool = False,
    mount_err: bool = False,
    depth_art: bool = False,
    deskew: bool = False,
    imu: bool = False,
) -> dict:
    """Per-robot sensor parameters, fixed for an episode. Training rigs draw a set per sample and OnlinePerception one
    per robot at every reset, so the policy acts on maps rendered as the encoder was trained.

    ``broad``: LiDAR range noise 1-3 cm and dropout 0-10 %, the shoulders' shadow (+-8-15 deg either side, swinging
    up to +-17 deg in half the robots), the robot's body in the depth image (``body_masks``), odometry drift x0.5-3
    (else exact sensors with nominal drift); ``mount_err``: +-2 cm / +-2 deg sensor mount errors the robot does not
    know about; ``depth_art``: per-robot stereo artifacts (``depth_artifacts``); ``deskew``: what IMU de-skew leaves
    of the torso's turn during a 0.1 s LiDAR sweep, a per-robot angular-rate error (|w| ~ U(0, 0.15) rad/s, <= 0.9
    deg over a sweep: ~3 cm at 2 m) turning each ray by its time in the sweep (``lidar_scan``); ``imu``: the IMU's
    roll / pitch bias (+-1 deg, ``imu_attitude_err``) and the gyro's yaw-rate bias (+-0.6 deg/s, ``gyro_turn``)."""
    sr = {"odo_scale": uniform(B, 0.5, 3.0, dev, gen) if broad else torch.ones(B, device=dev)}
    if broad:
        sr["lidar_noise"] = uniform((B, 1, 1), 0.01, 0.03, dev, gen)
        sr["dropout"] = uniform((B, 1, 1), 0.0, 0.1, dev, gen)
        sr["arm_amp"] = maybe_uniform((B, 1), 0.0, 0.3, 0.5, dev, gen)
        sr["arm_f"], sr["arm_ph"], sr["arm_hw"] = (
            uniform((B, 1), 0.4, 2.5, dev, gen),
            uniform((B, 1), 0.0, 2 * math.pi, dev, gen),
            uniform((B, 1), 0.14, 0.26, dev, gen),
        )
        sr["body"] = torch.ones(B, 1, dtype=torch.bool, device=dev)
    if mount_err:
        for k in ("lidar_err", "depth_err"):
            ang = uniform((B, 3), -0.035, 0.035, dev, gen)
            sr[k] = (uniform((B, 3), -0.02, 0.02, dev, gen), rot_rpy(ang[:, 0], ang[:, 1], ang[:, 2]))
    if depth_art:
        sr["depth_art"] = _depth_static(B, dev, gen)
    if deskew:
        w = torch.randn(B, 3, device=dev, generator=gen)
        sr["deskew"] = w / w.norm(dim=-1, keepdim=True) * uniform((B, 1), 0.0, 0.15, dev, gen)
    if imu:
        sr["imu_bias"] = uniform((B, 2), -IMU_BIAS, IMU_BIAS, dev, gen)
        sr["gyro_bias"] = uniform(B, -0.01, 0.01, dev, gen)
    return sr


def sensor_frames(sr: dict, t: torch.Tensor, gen=None) -> dict:
    """Per-scan draws at times ``t`` (B, F) [s]: the shoulders' swing (``arms``), which body pose hides which depth
    pixels (``body`` (B, F, W*H)), and the depth frames' time-stamp errors and repeats."""
    B, Fr = t.shape
    out = {}
    if "arm_amp" in sr:
        out["arms"] = (sr["arm_amp"] * torch.sin(2 * math.pi * sr["arm_f"] * t + sr["arm_ph"]), sr["arm_hw"])
    if "body" in sr:
        m = body_masks(t.device)
        out["body"] = m[torch.randint(0, len(m), (B, Fr), device=t.device, generator=gen)]
    if "depth_art" in sr:
        out["depth_art"] = {**sr["depth_art"], **_depth_frames(B, Fr, t.device, gen)}
    return out


def _depth_static(B: int, dev, gen=None) -> dict:
    return {
        "sigma_d": uniform((B, 1, 1), 0.05, 0.12, dev, gen),  # [px] disparity noise
        "lock": uniform((B, 1, 1), 4.0, 12.0, dev, gen),  # disparity locks to 1 / lock px steps
        "scale": 1 + uniform((B, 1, 1), -0.02, 0.02, dev, gen),  # range scale
        "holes": uniform((B, 1, 1), 0.0, 0.1, dev, gen),  # fraction of the image in blob holes
        "edge_drop": uniform((B, 1, 1), 0.1, 0.5, dev, gen),  # an edge pixel is lost with this probability ...
        "edge_blend": torch.rand(B, 1, 1, device=dev, generator=gen) < 0.2,  # ... or smeared toward the background
    }


def _depth_frames(B: int, frames: int, dev, gen=None) -> dict:
    return {
        "lat": uniform((B, frames), 0.0, 0.03, dev, gen),  # [s] error of the time stamp the frame is registered at
        "repeat": torch.rand(B, frames, device=dev, generator=gen) < 0.05,  # the camera sent the older frame again
    }


def depth_artifacts(B: int, frames: int, dev, gen=None) -> dict:
    """Per-robot stereo depth artifacts for ``depth_scan(art=...)``: the D435 noise model (disparity noise, pixel
    locking, the left band and shadows the right imager cannot see, flying pixels at edges) and the corruptions of
    Rudin et al. 2025 (Parkour in the Wild: blob holes, delays, repeated frames, scale)."""
    return {**_depth_static(B, dev, gen), **_depth_frames(B, frames, dev, gen)}


# ---------------------------------------------------------------- scans
def render_scans(
    hm, R, p, sens: dict, gen=None, lidar_rays: int = LIDAR_RAYS, graze: float = 0.0, depth: bool = False, prev=None
) -> list:
    """The scans of torso attitudes R (B, F, 3, 3) and pelvises p (B, F, 3) under the sensor model ``sens`` (a rig,
    or ``sensor_robot`` + ``sensor_frames`` entries): [(world points (B, F, n, 3), valid (B, F, n), sensor id)] for
    lift_points, sensor id 0 the LiDAR, 1 the depth camera. ``prev`` = (R, p) (B, 3, 3) / (B, 3) of the previous
    scan, for one frame at run time: the depth frame's time-stamp error and repeats need the frame before it, which
    training rigs have in their sequence."""
    lidar = sens.get("lidar_noise", LIDAR_NOISE), sens.get("dropout", 0.02), sens.get("lidar_err")
    pts, ok = lidar_scan(
        hm, R, p, lidar_rays, gen, *lidar, graze, sens.get("arms"), sens.get("deskew"), sens.get("sweep_v")
    )
    parts = [(pts, ok, 0)]
    if depth:
        Rd, pd, body, art = R, p, sens.get("body"), sens.get("depth_art")
        two = prev is not None and art is not None
        if two:
            Rd, pd = torch.cat((R, prev[0][:, None]), 1), torch.cat((p, prev[1][:, None]), 1)
            art = {k: torch.cat((v, v), 1) if k in DEPTH_FRAME_KEYS else v for k, v in art.items()}
            body = None if body is None else torch.cat((body, body), 1)
        dpts, dok = depth_scan(
            hm,
            Rd,
            pd,
            gen=gen,
            dropout=sens.get("dropout", 0.03),
            err=sens.get("depth_err"),
            graze=graze,
            body=body,
            art=art,
        )
        parts.append((dpts[:, :1], dok[:, :1], 1) if two else (dpts, dok, 1))
    return parts


def mount(R: torch.Tensor, p: torch.Tensor, pos, rpy) -> tuple[torch.Tensor, torch.Tensor]:
    """World pose of a head sensor: torso attitude R (..., 3, 3) about the waist, pelvis p (..., 3)."""
    dev = p.device
    w = torch.tensor(WAIST, device=dev)
    yaw_only = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    Rz = rot_rpy(torch.zeros_like(yaw_only), torch.zeros_like(yaw_only), yaw_only)
    o = p + (Rz @ w) + (R @ (torch.tensor(pos, device=dev) - w))
    Rm = rot_rpy(*(torch.tensor(float(a), device=dev) for a in rpy))
    return o, R @ Rm


def _cast(
    hm,
    o: torch.Tensor,
    Rs: torch.Tensor,
    d_s: torch.Tensor,
    err,
    tmax: float,
    graze: float,
    gen=None,
    true_ray: bool = False,
    d_true_s=None,
    o_off=None,
):
    """Cast sensor-frame rays ``d_s`` (..., n, 3) from the nominal mount (o (B, F, 3), Rs (B, F, 3, 3)), through the
    true mount if ``err``. Returns the range (B, F, n) (-1: no return), the nominal world directions the robot
    believes, and a grazing-angle dropout mask: a return is lost with probability ``graze`` (1 - |cos incidence|)^2;
    with ``true_ray`` also the true origin and directions. ``d_true_s``: the rays as actually cast, in the nominal
    sensor frame (de-skew residuals), when they differ from ``d_s``. ``o_off`` (B, F, n, 3): where each ray actually
    left from relative to the mount (the sensor moved during the sweep); the robot still believes the mount."""
    d_nom = (Rs.unsqueeze(-3) @ d_s.unsqueeze(-1)).squeeze(-1)
    ds_t = d_s if d_true_s is None else d_true_s
    o_t, d_t = o, (d_nom if d_true_s is None else (Rs.unsqueeze(-3) @ ds_t.unsqueeze(-1)).squeeze(-1))
    if err is not None:
        dpos, dR = err
        o_t = o + (Rs @ dpos[:, None, :, None]).squeeze(-1)
        d_t = ((Rs @ dR[:, None]).unsqueeze(-3) @ ds_t.unsqueeze(-1)).squeeze(-1)
    o_ray = o_t.unsqueeze(-2) if o_off is None else o_t.unsqueeze(-2) + o_off
    if graze > 0:  # the surface normal comes from the ray-cast kernel
        t, n = raycast(hm, o_ray, d_t, tmax, normals=True)
        cos = (d_t * n).sum(-1).abs()
        keep = torch.rand(t.shape, device=t.device, generator=gen) > graze * (1 - cos) ** 2
    else:
        t = raycast(hm, o_ray, d_t, tmax)
        keep = torch.ones_like(t, dtype=torch.bool)
    return (t, d_nom, keep, o_t, d_t) if true_ray else (t, d_nom, keep)


def mid360_angles(shp, device, gen=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Azimuth, elevation (shp) [rad]: shp[-1] rays evenly spread over SCAN_RAYS consecutive recorded ones from a random
    start. More rays than the sensor returns in a sweep are refused."""
    assert 0 < shp[-1] <= SCAN_RAYS, f"{shp[-1]} rays per scan, the MID-360 returns {SCAN_RAYS} per {SCAN_DT} s sweep"
    if device not in _pattern:
        _pattern[device] = torch.tensor(np.load(MID360_PATTERN, allow_pickle=False), device=device)
    a = _pattern[device]
    start = torch.randint(0, len(a), (*shp[:-1], 1), device=device, generator=gen)
    idx = (start + torch.arange(shp[-1], device=device) * (SCAN_RAYS // shp[-1])) % len(a)
    return a[idx, 0], a[idx, 1]


def lidar_scan(
    hm,
    R,
    p,
    n: int = LIDAR_RAYS,
    gen=None,
    noise=LIDAR_NOISE,
    dropout=0.02,
    err=None,
    graze: float = 0.0,
    arms=None,
    deskew=None,
    sweep_v=None,
):
    """MID-360 returns (..., n, 3) world points and a validity mask (..., n), ray angles from the recorded scan pattern.

    ``noise`` / ``dropout``: floats or per-robot tensors broadcasting to (B, F, n). ``arms`` = (swing (B, F),
    half-width (B, 1)) [rad]: rays steeper than 40 deg within the half-width of either side (+-90 deg from the
    torso's heading, plus the swing) hit an arm. ``deskew`` (B, 3) [rad/s]: the sensor was turned by deskew x (u - 1)
    x SCAN_DT when it cast the ray at time u of the sweep (u in [0, 1], the points registered at its end), relative
    to where de-skew believes; rays in pattern order sweep in time. ``sweep_v`` (B, F, 3) [m/s]: the sensor's world
    velocity over the sweep, which nothing removes (no position estimate on the robot): a ray cast at time u left
    from where the sensor was (u - 1) x SCAN_DT earlier, the point is registered at the sweep's end pose."""
    o, Rs = mount(R, p, LIDAR_POS, (math.pi, LIDAR_PITCH, 0.0))
    shp = (*p.shape[:-1], n)
    az, el = mid360_angles(shp, p.device, gen)
    d_s = torch.stack((el.cos() * az.cos(), el.cos() * az.sin(), el.sin()), -1)
    d_true_s, o_off = None, None
    if deskew is not None or sweep_v is not None:
        u = (torch.arange(n, device=p.device) / n).expand(shp)
    if sweep_v is not None:
        o_off = sweep_v.unsqueeze(-2) * ((u - 1.0) * SCAN_DT).unsqueeze(-1)
    if deskew is not None:
        th = deskew.view(-1, *([1] * (len(shp) - 1)), 3) * ((u - 1.0) * SCAN_DT).unsqueeze(-1)
        d_true_s = d_s + torch.cross(th, d_s, dim=-1)
        d_true_s = d_true_s / d_true_s.norm(dim=-1, keepdim=True)
    t, d, keep = _cast(hm, o, Rs, d_s, err, RANGE_MAX, graze, gen, d_true_s=d_true_s, o_off=o_off)
    ok = keep & (t > 0.1) & (torch.rand(shp, device=p.device, generator=gen) > dropout)
    if arms is not None:
        swing, hw = arms
        rel = torch.atan2(d[..., 1], d[..., 0]) - torch.atan2(R[..., 1, 0], R[..., 0, 0])[..., None]
        steep = d[..., 2] < -math.sin(math.radians(40))
        for side in (math.pi / 2, -math.pi / 2):
            off = torch.remainder(rel - side - swing[..., None] + math.pi, 2 * math.pi) - math.pi
            ok = ok & ~(steep & (off.abs() < hw[..., None]))
    t = t + torch.randn(shp, device=p.device, generator=gen) * noise
    return o.unsqueeze(-2) + d * t.unsqueeze(-1), ok


def depth_scan(hm, R, p, gen=None, dropout=0.03, err=None, graze: float = 0.0, body=None, art=None):
    """D435 depth pixels as world points (..., W*H, 3) and validity, pixel order column * H + row. ``body`` (B, F, W*H)
    bool: pixels the robot's own body hides (``body_masks``; a self-filter drops its returns on hardware). Without
    ``art`` the range noise grows with the square of the range; with ``art`` (``depth_artifacts``) the stereo artifacts
    instead: each ray lands anywhere in its pixel, and frame t is captured where the head was ``lat`` before its time
    stamp, between its pose and frame t + 1's (frame 0 is the newest)."""
    dev = p.device
    o, Rs = mount(R, p, DEPTH_POS, (0.0, DEPTH_PITCH, 0.0))
    W, H = DEPTH_RES
    a = torch.tan(torch.deg2rad(torch.tensor(DEPTH_FOV, device=dev) / 2))
    u = torch.linspace(-a[0], a[0], W, device=dev)
    v = torch.linspace(-a[1], a[1], H, device=dev)
    U, V = torch.meshgrid(u, v, indexing="ij")
    U, V = U.reshape(-1).expand(*p.shape[:-1], -1), V.reshape(-1).expand(*p.shape[:-1], -1)
    d_c = F.normalize(torch.stack((torch.ones_like(U), U, V), -1), dim=-1)  # pixel centres
    if art is not None:
        U = U + (torch.rand(U.shape, device=dev, generator=gen) - 0.5) * 2 * a[0] / W
        V = V + (torch.rand(V.shape, device=dev, generator=gen) - 0.5) * 2 * a[1] / H
    d_s = F.normalize(torch.stack((torch.ones_like(U), U, V), -1), dim=-1)
    o_c, Rs_c = o, Rs
    if art is not None and p.dim() == 3 and p.shape[1] > 1:  # captured between this pose and the older one
        al = (art["lat"] / SCAN_DT).clamp(max=1.0)[..., None]
        p_old, R_old = torch.cat((p[:, 1:], p[:, -1:]), 1), torch.cat((R[:, 1:], R[:, -1:]), 1)
        R_c = R @ so3_exp(al * so3_log(R.transpose(-1, -2) @ R_old))
        o_c, Rs_c = mount(R_c, p + al * (p_old - p), DEPTH_POS, (0.0, DEPTH_PITCH, 0.0))
    t, _, keep, o_true, d_true = _cast(hm, o_c, Rs_c, d_s, err, DEPTH_RANGE[1], graze, gen, true_ray=True)
    d = (Rs.unsqueeze(-3) @ d_s.unsqueeze(-1)).squeeze(-1)  # where the robot believes the ray went
    shp = t.shape
    ok = keep & (t > DEPTH_RANGE[0]) & (torch.rand(shp, device=dev, generator=gen) > dropout)
    if body is not None:
        ok = ok & ~body
    if art is None:
        t = t + torch.randn(shp, device=dev, generator=gen) * (0.002 + 0.004 * t.clamp(min=0) ** 2)
        return o.unsqueeze(-2) + d * t.unsqueeze(-1), ok
    t_c = _cast(hm, o_c, Rs_c, d_c, err, DEPTH_RANGE[1], 0.0, gen)[0]  # depth edges from the pixel centres
    t, ok = _stereo(hm, t, ok, o_true, Rs_c, d_true, d_s, art, W, H, a, gen, t_c)
    if t.shape[1] > 1:  # repeated frames: the older frame again, lifted with this frame's pose
        rep = art["repeat"].clone()
        rep[:, -1] = False
        t = torch.where(rep[..., None], torch.cat((t[:, 1:], t[:, -1:]), 1), t)
        ok = torch.where(rep[..., None], torch.cat((ok[:, 1:], ok[:, -1:]), 1), ok)
    return o.unsqueeze(-2) + d * t.unsqueeze(-1), ok


def _stereo(hm, t, ok, o, Rs, d_w, d_s, art, W: int, H: int, a, gen=None, t_c=None):
    """Stereo artifacts on true ranges ``t`` (B, F, W*H) of rays ``d_w`` (world) / ``d_s`` (camera) from the capture
    pose (o, Rs); ``t_c``: ranges through the pixel centres, for the depth edges. Returns the measured ranges and
    validity."""
    dev = t.device
    hit = o.unsqueeze(-2) + d_w * t.clamp(min=0).unsqueeze(-1)
    cos_ax = d_s[..., 0]  # depth = range x cos(angle to the optical axis)
    z = (t * cos_ax).clamp(min=1e-3)
    disp = DEPTH_F * DEPTH_BASELINE / z  # [px]
    # incidence: matching degrades on surfaces seen at a grazing angle
    e = torch.tensor([[0.02, 0.0], [0.0, 0.02]], device=dev)
    gx = (hm(hit[..., :2] + e[0]) - hm(hit[..., :2] - e[0])) / 0.04
    gy = (hm(hit[..., :2] + e[1]) - hm(hit[..., :2] - e[1])) / 0.04
    n = F.normalize(torch.stack((-gx, -gy, torch.ones_like(gx)), -1), dim=-1)
    cos_inc = (d_w * n).sum(-1).abs()
    disp = disp + art["sigma_d"] * (1 + 2 * (1 - cos_inc)) * torch.randn(t.shape, device=dev, generator=gen)
    disp = (disp * art["lock"]).round() / art["lock"]
    ok = ok & (disp > 0)
    # the right imager does not see the image's left band (closer than the disparity to its edge) ...
    left_px = (a[0] - d_s[..., 1] / cos_ax) / (2 * a[0]) * DEPTH_STREAM_W
    ok = ok & (left_px >= disp)
    # ... nor points hidden from it behind something closer (stereo shadow)
    o_r = o - Rs[..., :, 1] * DEPTH_BASELINE
    to_hit = hit - o_r.unsqueeze(-2)
    dist = to_hit.norm(dim=-1).clamp(min=1e-3)
    t_r = raycast(hm, o_r.unsqueeze(-2), to_hit / dist.unsqueeze(-1), DEPTH_RANGE[1] + 0.1)
    ok = ok & ~((t_r > 0) & (t_r < dist - 0.03))
    z_m = DEPTH_F * DEPTH_BASELINE / disp.clamp(min=1e-3) * art["scale"]
    t_m = z_m / cos_ax
    # flying pixels: at a depth discontinuity (a jump to a 4-neighbour well beyond the slope on the other side; ground
    # seen at a grazing angle changes fast but smoothly), lost or smeared toward the far side
    t_c = t if t_c is None else t_c
    img = torch.where(t_c > 0, t_c, torch.full_like(t_c, DEPTH_RANGE[1])).unflatten(-1, (W, H))
    pad = F.pad(img.flatten(0, -3)[:, None], (1, 1, 1, 1), mode="replicate")[:, 0].view(*img.shape[:-2], W + 2, H + 2)
    c, thr = pad[..., 1:-1, 1:-1], torch.clamp(0.03 * img, min=0.05)
    edge = torch.zeros_like(img, dtype=torch.bool)
    for lo, hi in ((pad[..., :-2, 1:-1], pad[..., 2:, 1:-1]), (pad[..., 1:-1, :-2], pad[..., 1:-1, 2:])):
        dm, dp = (c - lo).abs(), (hi - c).abs()
        edge |= ((dp > thr) & (dp > 2.5 * dm)) | ((dm > thr) & (dm > 2.5 * dp))
    far = (
        torch.stack((pad[..., :-2, 1:-1], pad[..., 2:, 1:-1], pad[..., 1:-1, :-2], pad[..., 1:-1, 2:]), -1)
        .max(-1)
        .values
    )
    edge, far = edge.flatten(-2), far.flatten(-2)
    r = torch.rand(t.shape, device=dev, generator=gen)
    smear = edge & art["edge_blend"] & (r < 0.5)
    t_m = torch.where(smear, t_m + 0.7 * torch.rand(t.shape, device=dev, generator=gen) * (far - t_m), t_m)
    ok = ok & ~(edge & ~art["edge_blend"] & (r < art["edge_drop"]))
    # blob holes: smooth noise below a per-robot quantile
    B_, F_ = t.shape[:2]
    blob = F.interpolate(
        torch.rand(B_ * F_, 1, max(2, W // 8), max(2, H // 8), device=dev, generator=gen),
        size=(W, H),
        mode="bicubic",
        align_corners=True,
    ).view(B_, F_, -1)
    blob = (blob - blob.mean(-1, keepdim=True)) / blob.std(-1, keepdim=True).clamp(min=1e-6)
    ok = ok & (0.5 * (1 + torch.erf(blob / math.sqrt(2))) >= art["holes"])
    return t_m, ok


# ---------------------------------------------------------------- into the map grid's frame
def to_grid_frame(pts: torch.Tensor, rig: dict) -> torch.Tensor:
    """World points measured at each frame (B, F, n, 3) -> the current heading frame as odometry places them (rig:
    ``p``, ``p_odom``, ``dpsi_odom``, ``p_now``, ``psi0``, ``zr``, optionally ``imu_err``)."""
    p, p_od, dpsi = rig["p"], rig["p_odom"], rig["dpsi_odom"]
    rel = pts - p.unsqueeze(-2)
    if "imu_err" in rig:  # levelled with the IMU's attitude, off by imu_err
        rel = torch.einsum("bfij,bfnj->bfni", rig["imu_err"], rel)
    c, s = dpsi.cos()[..., None], dpsi.sin()[..., None]
    rel = torch.stack((c * rel[..., 0] - s * rel[..., 1], s * rel[..., 0] + c * rel[..., 1], rel[..., 2]), -1)
    w = p_od.unsqueeze(-2) + rel  # where odometry puts the point
    p0, psi0 = rig["p_now"], rig["psi0"]
    d = w - p0[:, None, None, :]
    c0, s0 = psi0.cos()[:, None, None], psi0.sin()[:, None, None]
    return torch.stack(
        (c0 * d[..., 0] + s0 * d[..., 1], -s0 * d[..., 0] + c0 * d[..., 1], w[..., 2] - rig["zr"][:, None, None]), -1
    )


def lift_points(parts: list, rig: dict) -> dict:
    """Scans ``parts`` = [(world points (B, F, n, 3), valid (B, F, n), sensor id)] -> the points inside the grid, in
    its frame: ``xyz`` (P, 3), ``age`` (P,) [s], ``sensor`` (P,) 0 LiDAR / 1 depth, ``b`` (P,) sample index, ``frame``
    (P,) scan index, ``cell`` (P,) flat grid index."""
    B, Fr = rig["p"].shape[:2]
    out = {"xyz": [], "age": [], "sensor": [], "b": [], "frame": []}
    for pts, ok, sid in parts:
        g = to_grid_frame(pts, rig)  # (B, F, n, 3)
        n = g.shape[2]
        age = rig["age"][:, :, None].expand(B, Fr, n)
        bi = torch.arange(B, device=g.device)[:, None, None].expand(B, Fr, n)
        inside = (
            ok
            & (g[..., 0] >= GRID_X0)
            & (g[..., 0] < GRID_X0 + NX * CELL)
            & (g[..., 1] >= GRID_Y0)
            & (g[..., 1] < GRID_Y0 + NY * CELL)
            & (g[..., 2] > H_CLAMP[0] - 0.5)
            & (g[..., 2] < H_CLAMP[1] + 0.5)
        )
        out["xyz"].append(g[inside])
        out["age"].append(age[inside])
        out["b"].append(bi[inside])
        out["sensor"].append(torch.full_like(age[inside], float(sid)))
        out["frame"].append(torch.arange(Fr, device=g.device)[None, :, None].expand(B, Fr, n)[inside])
    out = {k: torch.cat(v) for k, v in out.items()}
    ix = ((out["xyz"][:, 0] - GRID_X0) / CELL).long().clamp(0, NX - 1)
    iy = ((out["xyz"][:, 1] - GRID_Y0) / CELL).long().clamp(0, NY - 1)
    out["cell"] = out["b"] * (NX * NY) + ix * NY + iy
    out["B"] = B
    return out
