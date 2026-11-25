"""Training data for the SOLE encoder: sensor rigs along random walks, and the encoder's targets.

A rig is one robot's sequence of scan poses. Now, the pelvis stands near a foot-drop site's stance point (or a random
standable point), its height, attitude and heading randomized; ``frames - 1`` earlier scans lie back along a walk at a
random speed and turn rate, 0.1 s apart, on the ground that continues from the stance ground (``walk_ground``). The
sensor model on these poses (``sensor_rig``) adds what odometry and the IMU believe and the per-scan draws. The walks
are broad by design: commands from backing up to 1.5 m/s with side steps, fast turns and standing still, changing once
within the window (stop and go); torso attitude from independent lean, sway, wobble and jitter; a crouch and a bob of
the pelvis in half the robots. No one way of walking is preferred, so the real robot stays inside the distribution.

Targets on the map grid (``grid_targets``): the true terrain height relative to the stance ground, and the affordance
label A* from the label model (sole/affordance/label_model.py) at every cell.
"""

from __future__ import annotations

import math

import torch

from sole.affordance.label_model import NOMINAL_PELVIS, LabelModel, nominal_cond, patch_features
from sole.encoder.grid import GRID, H_CLAMP, NX, NY
from sole.encoder.sensors import (
    SCAN_DT,
    SENSOR_RENDER_KEYS,
    depth_artifacts,
    gyro_turn,
    imu_attitude_err,
    maybe_uniform,
    rot_rpy,
    sensor_frames,
    sensor_robot,
    uniform,
)

PIT_DEPTH = 0.25  # [m] deeper than any stair step (the foot drops' largest drop)
_NEAR = ((0.0, 0.0), (0.12, 0.0), (-0.12, 0.0), (0.0, 0.1), (0.0, -0.1))  # [m] heading frame: under the feet's reach


def _ground_parts(hm, xy: torch.Tensor, psi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """At pelvis positions ``xy`` (..., 2) heading ``psi`` (...): the ground at the five points under the feet's reach
    (..., 5) and the stride ground (...): the lower of the highest ground within a stride ahead and behind (0.35 m along
    the heading)."""
    c, s = psi.cos()[..., None], psi.sin()[..., None]

    def at(off):
        pts = xy[..., None, :] + torch.stack((c * off[:, 0] - s * off[:, 1], s * off[:, 0] + c * off[:, 1]), -1)
        return hm(pts)

    near = at(torch.tensor(_NEAR, device=xy.device))
    ax, ay = torch.linspace(0.0875, 0.35, 4, device=xy.device), torch.tensor([-0.1, 0.0, 0.1], device=xy.device)
    ahead = torch.stack(torch.meshgrid(ax, ay, indexing="ij"), -1).reshape(-1, 2)
    stride = torch.minimum(
        at(ahead).max(-1).values, at(ahead * torch.tensor([-1.0, 1.0], device=xy.device)).max(-1).values
    )
    return near, stride


def support_height(hm, xy: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    """The highest ground a pelvis at ``xy`` could stand on: the highest of five points under its feet's reach. Over a
    pit deeper than a stair step a walking robot strides across it, so the stride ground instead; ground higher on one
    side only is a step, a ledge or a box the robot stands below. Where a robot may stand: not more than PIT_DEPTH below
    it (scripts/train_encoder.py's random sites); a walk's ground is ``walk_ground``."""
    near, stride = _ground_parts(hm, xy, psi)
    near = near.max(-1).values
    return torch.where(near < stride - PIT_DEPTH, stride, near)


def walk_ground(hm, xy: torch.Tensor, psi: torch.Tensor, z_now: torch.Tensor, now: torch.Tensor) -> torch.Tensor:
    """The ground (B, F) under a walking robot's pelvis at its scans ``xy`` (B, F, 2), ``psi`` (B, F) (newest first),
    continuing from the stance ground ``z_now`` (B,) it stands on now: scans at the current pose (``now`` (B, F)) stand
    on it, and back in time each scan on the ground under its feet's reach closest in height to the newer scan's (feet
    keep to footholds at the stance's height and change level only where none is left within reach); over a pit deeper
    than a stair step the stride ground (``support_height``). The highest ground within reach would put older scans
    above the footholds a walking robot's pelvis follows, and drop the walk in its last 0.1 s."""
    near, stride = _ground_parts(hm, xy, psi)
    pit = near.max(-1).values < stride - PIT_DEPTH
    g, out = z_now, []
    for t in range(xy.shape[1]):
        c = near[:, t]
        pick = c.gather(-1, (c - g[:, None]).abs().argmin(-1, keepdim=True))[:, 0]
        g = torch.where(now[:, t], z_now, torch.where(pit[:, t], stride[:, t], pick))
        out.append(g)
    return torch.stack(out, 1)


def _periodic(age: torch.Tensor, amp: torch.Tensor, dev, gen=None, f=(0.4, 2.5)) -> torch.Tensor:
    """amp (B, 1) x a sine of random frequency [Hz] and phase over the scans' times ``age`` (B, F)."""
    B = age.shape[0]
    return amp * torch.sin(
        2 * math.pi * uniform((B, 1), *f, dev, gen) * age + uniform((B, 1), 0.0, 2 * math.pi, dev, gen)
    )


def _smooth(age: torch.Tensor, amp: torch.Tensor, dev, gen=None, n: int = 3) -> torch.Tensor:
    """Smooth irregular motion: amp (B, 1) x a sum of n sines of random 0.1-3 Hz frequencies and phases."""
    B = age.shape[0]
    f, ph = uniform((B, n, 1), 0.1, 3.0, dev, gen), uniform((B, n, 1), 0.0, 2 * math.pi, dev, gen)
    return amp * torch.sin(2 * math.pi * f * age[:, None] + ph).sum(1) / math.sqrt(n)


def _attitude(age: torch.Tensor, dev, gen=None):
    """Torso roll, pitch and yaw relative to the walking heading (B, F), each the sum of independent parts present in
    about half the robots: a constant lean, a periodic sway at any 0.4-2.5 Hz, smooth irregular wobble, and jitter;
    15 % of robots are calm (jitter only)."""
    B, Fr = age.shape
    calm = (torch.rand(B, 1, device=dev, generator=gen) < 0.15).float()
    out = []
    for lean, sway, wob in (((-0.25, 0.25), 0.35, 0.15), ((-0.4, 0.3), 0.2, 0.12), ((-0.2, 0.2), 0.2, 0.1)):
        a = (
            maybe_uniform((B, 1), *lean, 0.5, dev, gen)
            + _periodic(age, maybe_uniform((B, 1), 0.0, sway, 0.5, dev, gen), dev, gen)
            + _smooth(age, maybe_uniform((B, 1), 0.0, wob, 0.5, dev, gen), dev, gen)
        )
        out.append((1 - calm) * a + uniform((B, Fr), -1, 1, dev, gen) * uniform((B, 1), 0.0, 0.03, dev, gen))
    return out[0].clamp(-0.5, 0.5), out[1].clamp(-0.6, 0.45), out[2]


def _commands(B: int, dev, gen=None):
    """Walking commands (vx, vy, wz): anything from backing up to running, side steps and fast turns, 15 % standing
    still."""
    move = (torch.rand(B, device=dev, generator=gen) > 0.15).float()
    return (
        move * uniform(B, -0.4, 1.5, dev, gen),
        move * uniform(B, -0.35, 0.35, dev, gen),
        move * uniform(B, -1.0, 1.0, dev, gen),
    )


def sweep_velocity(p: torch.Tensor) -> torch.Tensor:
    """The pelvis's velocity (B, F, 3) over the sweep that ends at each scan, from the scans' pelvises ``p`` (B, F, 3)
    SCAN_DT apart, newest first (the oldest scan: the next one's; one scan: 0)."""
    if p.shape[1] < 2:
        return torch.zeros_like(p)
    v = (p[:, :-1] - p[:, 1:]) / SCAN_DT
    return torch.cat((v, v[:, -1:]), 1)


def sample_rigs(
    hm,
    st: torch.Tensor,
    yaw: torch.Tensor,
    z_ref: torch.Tensor,
    frames: int,
    gen=None,
    mount_err: bool = False,
    deskew: bool = False,
    imu: bool = False,
) -> dict:
    """Scan poses for B sites. Now: the pelvis near the stance point ``st`` (B, 2), heading ~``yaw``, standing on
    ``z_ref``. Scans: ``frames`` of them SCAN_DT apart, the newest now, back along a walk on the ground that continues
    from ``z_ref``.

    Returns the current pelvis ``p_now`` (B, 3), heading ``psi0`` and stance ground ``zr`` = pelvis z - NOMINAL_PELVIS;
    per scan the pelvis ``p`` (B, F, 3), torso attitude ``R`` (B, F, 3, 3), heading ``psi``, ``age`` (B, F) and the
    pelvis's velocity over its sweep ``v_scan``; and ``sensor_rig``'s sensor model on these poses for robots with the
    broad sensor draws (``sensor_robot``): ``mount_err`` / ``deskew`` / ``imu`` as there."""
    B, dev = st.shape[0], st.device
    psi0 = yaw + uniform(B, -0.25, 0.25, dev, gen)
    c, s = psi0.cos(), psi0.sin()
    off = torch.stack((uniform(B, -0.15, 0.1, dev, gen), uniform(B, -0.12, 0.12, dev, gen)), -1)
    xy0 = st + torch.stack((c * off[:, 0] - s * off[:, 1], s * off[:, 0] + c * off[:, 1]), -1)
    # a zero latency draw for the newest scan: it keeps the released encoders' random stream
    age = uniform(B, 0.0, 0.0, dev, gen)[:, None] + SCAN_DT * torch.arange(frames, device=dev)
    torch.rand((B, 1), device=dev, generator=gen)  # unused stride rate (same reason)
    crouch = maybe_uniform(B, -0.1, 0.05, 0.5, dev, gen)
    bob = _periodic(age, maybe_uniform((B, 1), 0.0, 0.04, 0.5, dev, gen), dev, gen, f=(0.8, 5.0))
    z0 = z_ref + NOMINAL_PELVIS + crouch + bob[:, 0] + uniform(B, -0.04, 0.04, dev, gen) * 0.25
    cmd1, cmd2 = _commands(B, dev, gen), _commands(B, dev, gen)
    dt = 0.02
    nsub = int(math.ceil((SCAN_DT * (frames - 1)) / dt))
    t_switch = uniform(B, 0.0, nsub * dt, dev, gen)
    xys, psis = [xy0], [psi0]
    for i in range(nsub):  # integrate the walk backwards in time (the commands switch once, at t_switch)
        xy, psi = xys[-1], psis[-1]
        old = i * dt >= t_switch
        vx, vy, wz = (torch.where(old, b, a) for a, b in zip(cmd1, cmd2))
        cc, ss = psi.cos(), psi.sin()
        xys.append(xy - dt * torch.stack((cc * vx - ss * vy, ss * vx + cc * vy), -1))
        psis.append(psi - dt * wz)
    j = (age / dt).round().long().clamp(max=nsub)
    xy = torch.gather(torch.stack(xys, 1), 1, j[..., None].expand(-1, -1, 2))
    psi = torch.gather(torch.stack(psis, 1), 1, j)
    z_smooth = walk_ground(hm, xy, psi, z_ref, j == 0) + NOMINAL_PELVIS + crouch[:, None] + bob
    z = z_smooth + uniform((B, frames), -0.04, 0.04, dev, gen) * 0.25
    z = torch.where(j == 0, z0[:, None], z)
    p = torch.cat((xy, z[..., None]), -1)
    # the pelvis's velocity over each sweep (not the per-scan z noise): smears the LiDAR's points (lidar_scan sweep_v)
    v_scan = sweep_velocity(torch.cat((xy, z_smooth[..., None]), -1))
    # unused walking-sway draws (a narrower torso model), kept for the released encoders' random stream
    for shape in ((B, 2), (B, 1), (B, frames), (B, 1), (B, 1), (B, frames), (B, frames), (B, frames)):
        torch.rand(shape, device=dev, generator=gen)
    roll_b, pitch_b, yaw_b = _attitude(age, dev, gen)
    R = rot_rpy(roll_b, pitch_b, psi + yaw_b)
    sr = sensor_robot(B, dev, gen, broad=True, mount_err=mount_err, deskew=deskew, imu=imu)
    rig = {
        "p": p,
        "R": R,
        "psi": psi,
        "age": age,
        "v_scan": v_scan,
        "p_now": torch.cat((xy0, z0[:, None]), -1),
        "psi0": psi0,
        "zr": z0 - NOMINAL_PELVIS,
    }
    return sensor_rig(rig, sr, gen)


def sensor_rig(rig: dict, sr: dict, gen=None) -> dict:
    """The sensor model on a rig's scan poses (``p`` (B, F, 3), ``R``, ``psi``, ``age`` (B, F), newest first) for robots
    with sensors ``sr`` (sensor_robot): what odometry believes (``p_odom``, ``dpsi_odom``: a random walk back in time
    from now, 5 mm, 5 mm, 2 mm, 0.003 rad per SCAN_DT x the robot's ``odo_scale``), with an IMU (``imu_bias`` in sr)
    each scan's attitude error ``imu_err`` and the gyro's turn ``dpsi_imu`` from scan t + 1 to scan t (the oldest: 0),
    and the per-scan draws (sensor_frames)."""
    p, psi, age = rig["p"], rig["psi"], rig["age"]
    B, frames = psi.shape
    dev = p.device
    scale = torch.cat((age[:, :1], torch.full_like(age[:, 1:], SCAN_DT)), 1).div(SCAN_DT).sqrt()[..., None]
    scale = scale * sr["odo_scale"][:, None, None]
    step = (
        torch.randn(B, frames, 3, device=dev, generator=gen) * torch.tensor([0.005, 0.005, 0.002], device=dev) * scale
    )
    dyaw = torch.randn(B, frames, device=dev, generator=gen) * 0.003 * scale[..., 0]
    rig = {**rig, "p_odom": p + step.cumsum(1), "dpsi_odom": dyaw.cumsum(1)}
    if "imu_bias" in sr:
        rig["imu_err"] = imu_attitude_err(sr, psi, gen)
        dpsi = torch.remainder(psi[:, :-1] - psi[:, 1:] + math.pi, 2 * math.pi) - math.pi
        rig["dpsi_imu"] = torch.cat((gyro_turn(sr, dpsi, gen), torch.zeros(B, 1, device=dev)), 1)
    rig.update({k: v for k, v in sr.items() if k in SENSOR_RENDER_KEYS})
    rig.update(sensor_frames(sr, age, gen))
    return rig


def encoder_rig(rig: dict, gen=None, depth_art: bool = True, sweep_motion: bool = True) -> dict:
    """What the encoder's training adds to a ``sensor_rig``: per-robot stereo depth artifacts (drawn after the rig), and
    with ``sweep_motion`` the pelvis's velocity over each sweep, which smears the LiDAR's points (``sweep_v``)."""
    if depth_art:
        rig["depth_art"] = depth_artifacts(rig["p"].shape[0], rig["p"].shape[1], rig["p"].device, gen)
    if sweep_motion:
        rig["sweep_v"] = rig["v_scan"]
    return rig


def flat_rig(rig: dict) -> dict:
    """Every scan of ``rig`` (B, F) as its own one-scan sample (B * F, 1), sample b * F + t = frame t of robot b."""
    B, Fr = rig["p"].shape[:2]
    p = rig["p"].reshape(B * Fr, 1, 3)
    z = torch.zeros(B * Fr, 1, device=p.device)
    out = {
        "p": p,
        "R": rig["R"].reshape(B * Fr, 1, 3, 3),
        "age": z,
        "p_odom": p,
        "dpsi_odom": z,
        "p_now": p[:, 0],
        "psi0": rig["psi"].reshape(B * Fr),
        "zr": p[:, 0, 2] - NOMINAL_PELVIS,
    }
    if "imu_err" in rig:
        out["imu_err"] = rig["imu_err"].reshape(B * Fr, 1, 3, 3)
    return out


def frame_points(P: dict, Fr: int, t: int = 0) -> dict:
    """The points of frame t of every robot from a ``flat_rig`` lift, indexed by robot."""
    sel = P["b"] % Fr == t
    b = P["b"][sel] // Fr
    return {
        "xyz": P["xyz"][sel],
        "age": P["age"][sel],
        "sensor": P["sensor"][sel],
        "frame": torch.zeros_like(b),
        "b": b,
        "cell": P["cell"][sel] - (P["b"][sel] - b) * (NX * NY),
        "B": P["B"] // Fr,
    }


def frame_rig(rig: dict, t: int) -> dict:
    """The one-scan rig of frame t of ``rig`` (as sample_rigs returns it): that scan is now."""
    p = rig["p"][:, t : t + 1]
    B = p.shape[0]
    return {
        "p": p,
        "R": rig["R"][:, t : t + 1],
        "age": torch.zeros(B, 1, device=p.device),
        "p_odom": p,
        "dpsi_odom": torch.zeros(B, 1, device=p.device),
        "p_now": p[:, 0],
        "psi0": rig["psi"][:, t],
        "zr": p[:, 0, 2] - NOMINAL_PELVIS,
    }


# ---------------------------------------------------------------- targets
def grid_world(rig: dict) -> torch.Tensor:
    """World xy of the grid cells (B, NX, NY, 2) for the true current pose."""
    G = GRID.to(rig["p_now"].device)
    c, s = rig["psi0"].cos()[:, None, None], rig["psi0"].sin()[:, None, None]
    return rig["p_now"][:, None, None, :2] + torch.stack(
        (c * G[..., 0] - s * G[..., 1], s * G[..., 0] + c * G[..., 1]), -1
    )


@torch.no_grad()
def grid_targets(
    hm, hm_stab, stab: LabelModel, rig: dict, cond: torch.Tensor | None = None, yaw_rel: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """True heights relative to the stance ground and the affordance label A* (B, NX, NY) each, for touchdown conditions
    ``cond`` (B, COND_DIM) per robot (default: the nominal touchdown) and a sole turned by ``yaw_rel`` (B,) from the
    heading. ``hm_stab``: the heightfield the label model reads (blurred by PATCH_BLUR)."""
    w = grid_world(rig)
    h = (hm(w) - rig["zr"][:, None, None]).clamp(*H_CLAMP)
    psi = rig["psi0"] if yaw_rel is None else rig["psi0"] + yaw_rel
    yaw = psi[:, None, None].expand(w.shape[:-1])
    f = patch_features(hm_stab, w, yaw, rig["zr"][:, None, None].expand(w.shape[:-1]))
    c = nominal_cond(f.shape[:-1], f.device) if cond is None else cond[:, None, None].expand(*f.shape[:-1], -1)
    return h, stab.prob(f, c)


def to_grid_coords(rig: dict, xy: torch.Tensor) -> torch.Tensor:
    """World xy (B, 2) -> heading-frame xy relative to the current pelvis (B, 2)."""
    d = xy - rig["p_now"][:, :2]
    c, s = rig["psi0"].cos(), rig["psi0"].sin()
    return torch.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), -1)
