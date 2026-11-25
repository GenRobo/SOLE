"""The head sensors' scans for OnlinePerception (the policy's training loop) at a fixed size and without host syncs.

Twins of sensors.render_scans / lidar_scan / depth_scan / _stereo and lift_points + VoxelEncoder that draw the same
random numbers in the same order with the same per-robot shapes, and differ only in how they compute:

* per-ray rotations are elementwise products, not batched matrix-vector products (cuBLAS splits those into ~600 gemv
  launches per 512 robots), rounded as cuBLAS rounds them (``rot``);
* the points are never compacted (no boolean-mask reads): the voxel counts add every point, invalid ones and those off
  the grid with weight 0 (the deployed runtime's voxel_counts does the same);
* constants live on the device (built once, not copied from host lists on every call);
* depth rays of the previous frame (cast only for a repeated frame) are skipped for robots whose frame is not repeated;
* each LiDAR ray is cast only as far as a point it measures could still land on the grid (``_grid_reach``);
* with ``jit`` the arithmetic between the ray casts and the draws runs through torch.compile, its roundings made
  explicit (``rot64``) so the compiled code computes what the eager code does.

sensors.py keeps the originals: the encoder's training and the deployed runtime use them.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from sole.encoder.grid import CELL, GRID_X0, GRID_Y0, H_CLAMP, NX, NY
from sole.encoder.raycast import RANGE_MAX
from sole.encoder.raycast import raycast_masked as raycast
from sole.encoder.sensors import (
    DEPTH_BASELINE,
    DEPTH_F,
    DEPTH_FOV,
    DEPTH_FRAME_KEYS,
    DEPTH_PITCH,
    DEPTH_POS,
    DEPTH_RANGE,
    DEPTH_RES,
    DEPTH_STREAM_W,
    LIDAR_NOISE,
    LIDAR_PITCH,
    LIDAR_POS,
    LIDAR_RAYS,
    SCAN_DT,
    WAIST,
    mid360_angles,
    rot_rpy,
    to_grid_frame,
)
from sole.utils.rotations import so3_exp, so3_log

_CONST: dict = {}


def _const(dev) -> dict:
    """Device constants: the mounts' rotations, the depth camera's field of view (computed on the device once), the
    stereo slope offsets, the odometry steps."""
    key = str(dev)
    if key not in _CONST:
        c = {
            "waist": torch.tensor(WAIST, device=dev),
            "lidar_pos": torch.tensor(LIDAR_POS, device=dev),
            "depth_pos": torch.tensor(DEPTH_POS, device=dev),
            "odo": torch.tensor([0.005, 0.005, 0.002], device=dev),
            "e": torch.tensor([[0.02, 0.0], [0.0, 0.02]], device=dev),
        }
        for name, rpy in (("lidar_rm", (math.pi, LIDAR_PITCH, 0.0)), ("depth_rm", (0.0, DEPTH_PITCH, 0.0))):
            c[name] = rot_rpy(*(torch.tensor(float(a), device=dev) for a in rpy))
        c["fov"] = torch.tan(torch.deg2rad(torch.tensor(DEPTH_FOV, device=dev) / 2))
        c["fov_f"] = (float(c["fov"][0]), float(c["fov"][1]))  # linspace takes its ends as Python floats
        _CONST[key] = c
    return _CONST[key]


def mount(R: torch.Tensor, p: torch.Tensor, which: str) -> tuple[torch.Tensor, torch.Tensor]:
    """sensors.mount with device constants (the same per-robot products); ``which``: "lidar" or "depth"."""
    c = _const(p.device)
    w = c["waist"]
    yaw_only = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    Rz = rot_rpy(torch.zeros_like(yaw_only), torch.zeros_like(yaw_only), yaw_only)
    o = p + (Rz @ w) + (R @ (c[f"{which}_pos"] - w))
    return o, R @ c[f"{which}_rm"]


def rot(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """A (..., 3, 3) @ x (..., 3) -> (..., 3) as elementwise products; A broadcasts over x's ray axis (A (B, F, 1, 3,
    3)). Rounded as cuBLAS's batched gemv rounds the matmul of sensors.py (fma(a1, x1, a0 x0) + a2 x2; addcmul is an
    fma on CUDA): bit for bit the same rays, where any other order moves ~20 % of them by an ulp and a ray grazing an
    edge then hits another surface."""
    return torch.stack(
        [torch.addcmul(A[..., i, 0] * x[..., 0], A[..., i, 1], x[..., 1]) + A[..., i, 2] * x[..., 2] for i in range(3)],
        -1,
    )


def rot64(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """rot with every rounding explicit (float64 products of float32 values are exact): for compiled code, which may
    fuse a product and a sum into an fma wherever it likes."""
    out = []
    for i in range(3):
        p0 = (A[..., i, 0].double() * x[..., 0].double()).float()
        s1 = (A[..., i, 1].double() * x[..., 1].double() + p0.double()).float()
        out.append(s1 + (A[..., i, 2].double() * x[..., 2].double()).float())
    return torch.stack(out, -1)


_JIT: dict = {}


def _jit(fn, on: bool):
    """``fn`` through torch.compile (static shapes) when ``on``: the pure arithmetic between the ray casts and the
    draws, which stay outside (torch's generator draws the same numbers in the same order either way)."""
    if not on:
        return fn
    if fn not in _JIT:
        _JIT[fn] = torch.compile(fn, dynamic=False)
    return _JIT[fn]


def _cast(hm, o, Rs, d_s, err, tmax: float, graze: float, gen=None, true_ray: bool = False, mask=None):
    """sensors._cast with elementwise rotations (the depth camera's; lidar_scan has its own); ``mask``: rays to cast."""
    d_nom = rot(Rs.unsqueeze(-3), d_s)
    o_t, d_t = o, d_nom
    if err is not None:
        dpos, dR = err
        o_t = o + (Rs @ dpos[:, None, :, None]).squeeze(-1)
        d_t = rot((Rs @ dR[:, None]).unsqueeze(-3), d_s)
    o_ray = o_t.unsqueeze(-2)
    if graze > 0:
        t, n = raycast(hm, o_ray, d_t, tmax, normals=True, mask=mask)
        cos = (d_t * n).sum(-1).abs()
        keep = torch.rand(t.shape, device=t.device, generator=gen) > graze * (1 - cos) ** 2
    else:
        t = raycast(hm, o_ray, d_t, tmax, mask=mask)
        keep = torch.ones_like(t, dtype=torch.bool)
    return (t, d_nom, keep, o_t, d_t) if true_ray else (t, d_nom, keep)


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
    jit: bool = False,
    grid=None,
):
    """sensors.lidar_scan (``jit``: the arithmetic around the cast compiled). ``grid`` = (pelvis (B, 3), heading (B,),
    stance ground (B,)) of the map grid the points are counted on: each ray is cast only as far as a point it measures
    could still land on the grid (_grid_reach), which changes no count."""
    o, Rs = mount(R, p, "lidar")
    shp = (*p.shape[:-1], n)
    az, el = mid360_angles(shp, p.device, gen)
    u = None
    if deskew is not None or sweep_v is not None:
        u = (torch.arange(n, device=p.device) / n).expand(shp)
    dpos, dR = err if err is not None else (None, None)
    o_ray, d_t, d = _jit(_lidar_rays, jit)(o, Rs, az, el, u, sweep_v, deskew, dpos, dR, jit)
    cap = None if grid is None else _jit(_grid_reach, jit)(o, d, *grid)
    lose = graze > 0
    if lose:
        t, nrm = raycast(hm, o_ray, d_t, RANGE_MAX, normals=True, tcap=cap)
        keep_r = torch.rand(t.shape, device=t.device, generator=gen)  # _cast's grazing draw
    else:
        t, nrm, keep_r = raycast(hm, o_ray, d_t, RANGE_MAX, tcap=cap), None, None
    drop_r = torch.rand(shp, device=p.device, generator=gen)
    noise_r = torch.randn(shp, device=p.device, generator=gen)
    swing, hw = arms if arms is not None else (None, None)
    return _jit(_lidar_returns, jit)(
        t, d, d_t, nrm, o, R, keep_r, drop_r, noise_r, graze, lose, dropout, noise, swing, hw
    )


def _lidar_rays(o, Rs, az, el, u, sweep_v, deskew, dpos, dR, exact64: bool):
    """lidar_scan's rays before the cast (sensors.lidar_scan and _cast): where each leaves from, where it goes, and
    where the robot believes it went. ``exact64``: the rotations rounded as cuBLAS rounds them through float64
    products (the compiled code would fuse addcmul's neighbours into other fmas)."""
    d_s = torch.stack((el.cos() * az.cos(), el.cos() * az.sin(), el.sin()), -1)
    d_true_s, o_off = None, None
    if sweep_v is not None:
        o_off = sweep_v.unsqueeze(-2) * ((u - 1.0) * SCAN_DT).unsqueeze(-1)
    if deskew is not None:
        th = deskew.view(-1, *([1] * (u.dim() - 1)), 3) * ((u - 1.0) * SCAN_DT).unsqueeze(-1)
        d_true_s = d_s + torch.cross(th, d_s, dim=-1)
        d_true_s = d_true_s / d_true_s.norm(dim=-1, keepdim=True)
    r = rot64 if exact64 else rot
    d_nom = r(Rs.unsqueeze(-3), d_s)
    ds_t = d_s if d_true_s is None else d_true_s
    o_t, d_t = o, (d_nom if d_true_s is None else r(Rs.unsqueeze(-3), ds_t))
    if dpos is not None:
        o_t = o + (Rs @ dpos[:, None, :, None]).squeeze(-1)
        d_t = r((Rs @ dR[:, None]).unsqueeze(-3), ds_t)
    o_ray = o_t.unsqueeze(-2) if o_off is None else o_t.unsqueeze(-2) + o_off
    return o_ray, d_t, d_nom


REACH_MARGIN = 1.0  # [m] _grid_reach's box around the grid


def _grid_reach(o, d, p0, psi0, zr):
    """How far along each ray (the believed one: mount ``o`` (B, F, 3), direction ``d`` (B, F, n, 3)) its point stays
    within REACH_MARGIN of the map grid (x, y in the heading frame of ``p0`` (B, 3), ``psi0`` (B,); heights within
    H_CLAMP +- 0.5 of the stance ground ``zr``) -> (B, F, n). A return beyond it lands off the grid: the true ray
    differs from the believed one by the mount error (2 cm, 2 deg), de-skew (<= 0.9 deg) and the sweep's motion (~0.1
    s of walking), the point by the range noise (<= 3 cm sigma) and the IMU's levelling (a few degrees about the
    pelvis: < 0.3 m at the 4 m range), all well inside the margin. Casting no farther changes no count (a hit beyond
    the cap reads -1, invalid; one in the last cell before it rounds differently, off the grid either way)."""
    m = REACH_MARGIN
    c, s = psi0.cos()[:, None, None], psi0.sin()[:, None, None]  # (B, 1, 1)
    rel = (o - p0[:, None])[..., None, :]  # (B, F, 1, 3)
    ox, oy, oz = c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1], rel[..., 2]
    dx, dy, dz = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]
    dzr = (zr - p0[:, 2])[:, None, None]
    out = torch.full_like(dx, float("inf"))
    for q, dq, lo, hi in (
        (ox, dx, GRID_X0 - m, GRID_X0 + NX * CELL + m),
        (oy, dy, GRID_Y0 - m, GRID_Y0 + NY * CELL + m),
        (oz, dz, dzr + (H_CLAMP[0] - 0.5 - m), dzr + (H_CLAMP[1] + 0.5 + m)),
    ):
        up, down = (hi - q) / dq.clamp(min=1e-9), (lo - q) / dq.clamp(max=-1e-9)
        out = torch.minimum(out, torch.where(dq > 0, up, torch.where(dq < 0, down, float("inf"))))
    return out


def _lidar_returns(t, d, d_t, nrm, o, R, keep_r, drop_r, noise_r, graze, lose: bool, dropout, noise, swing, hw):
    """lidar_scan after the cast, its draws given: validity (grazing, range, dropout, the arms) and noisy points."""
    ok = (t > 0.1) & (drop_r > dropout)
    if lose:
        cos = (d_t * nrm).sum(-1).abs()
        ok = (keep_r > graze * (1 - cos) ** 2) & ok
    if swing is not None:
        rel = torch.atan2(d[..., 1], d[..., 0]) - torch.atan2(R[..., 1, 0], R[..., 0, 0])[..., None]
        steep = d[..., 2] < -math.sin(math.radians(40))
        for side in (math.pi / 2, -math.pi / 2):
            off = torch.remainder(rel - side - swing[..., None] + math.pi, 2 * math.pi) - math.pi
            ok = ok & ~(steep & (off.abs() < hw[..., None]))
    t = t + noise_r * noise
    return o.unsqueeze(-2) + d * t.unsqueeze(-1), ok


def depth_scan(
    hm, R, p, gen=None, dropout=0.03, err=None, graze: float = 0.0, body=None, art=None, need=None, jit: bool = False
):
    """sensors.depth_scan; ``need`` (B, F) bool: frames whose rays must be cast (the others' rays read -1). Only valid
    where the frames not needed reach no output: the older frame of render_scans' pair outside a repeat. ``jit`` (with
    stereo artifacts): _depth_art_jit."""
    if jit and art is not None:
        return _depth_art_jit(hm, R, p, gen, dropout, err, graze, body, art, need)
    dev = p.device
    c = _const(dev)
    o, Rs = mount(R, p, "depth")
    W, H = DEPTH_RES
    a = c["fov"]
    u = torch.linspace(-c["fov_f"][0], c["fov_f"][0], W, device=dev)
    v = torch.linspace(-c["fov_f"][1], c["fov_f"][1], H, device=dev)
    U, Vv = torch.meshgrid(u, v, indexing="ij")
    U, Vv = U.reshape(-1).expand(*p.shape[:-1], -1), Vv.reshape(-1).expand(*p.shape[:-1], -1)
    d_c = F.normalize(torch.stack((torch.ones_like(U), U, Vv), -1), dim=-1)
    if art is not None:
        U = U + (torch.rand(U.shape, device=dev, generator=gen) - 0.5) * 2 * a[0] / W
        Vv = Vv + (torch.rand(Vv.shape, device=dev, generator=gen) - 0.5) * 2 * a[1] / H
    d_s = F.normalize(torch.stack((torch.ones_like(U), U, Vv), -1), dim=-1)
    o_c, Rs_c = o, Rs
    if art is not None and p.dim() == 3 and p.shape[1] > 1:
        al = (art["lat"] / SCAN_DT).clamp(max=1.0)[..., None]
        p_old, R_old = torch.cat((p[:, 1:], p[:, -1:]), 1), torch.cat((R[:, 1:], R[:, -1:]), 1)
        R_c = R @ so3_exp(al * so3_log(R.transpose(-1, -2) @ R_old))
        o_c, Rs_c = mount(R_c, p + al * (p_old - p), "depth")
    mask = None if need is None else need[..., None]
    t, _, keep, o_true, d_true = _cast(hm, o_c, Rs_c, d_s, err, DEPTH_RANGE[1], graze, gen, true_ray=True, mask=mask)
    d = rot(Rs.unsqueeze(-3), d_s)
    shp = t.shape
    ok = keep & (t > DEPTH_RANGE[0]) & (torch.rand(shp, device=dev, generator=gen) > dropout)
    if body is not None:
        ok = ok & ~body
    if art is None:
        t = t + torch.randn(shp, device=dev, generator=gen) * (0.002 + 0.004 * t.clamp(min=0) ** 2)
        return o.unsqueeze(-2) + d * t.unsqueeze(-1), ok
    t_c = _cast(hm, o_c, Rs_c, d_c, err, DEPTH_RANGE[1], 0.0, gen, mask=mask)[0]
    t, ok = _stereo(hm, t, ok, o_true, Rs_c, d_true, d_s, art, W, H, a, gen, t_c, mask)
    return o.unsqueeze(-2) + d * t.unsqueeze(-1), ok


def _depth_art_jit(hm, R, p, gen, dropout, err, graze: float, body, art: dict, need):
    """depth_scan with stereo artifacts for compiled code: its draws made first, in depth_scan's order (they depend on
    shapes only: the same numbers), the arithmetic between its three casts compiled (_depth_rays, _stereo_a, _stereo_b).
    The frames are placed by the ones after them (render_scans' pair)."""
    dev = p.device
    c = _const(dev)
    W, H = DEPTH_RES
    B, Fr = p.shape[:2]
    shp = (B, Fr, W * H)
    u = torch.linspace(-c["fov_f"][0], c["fov_f"][0], W, device=dev)
    v = torch.linspace(-c["fov_f"][1], c["fov_f"][1], H, device=dev)
    U, Vv = torch.meshgrid(u, v, indexing="ij")
    U, Vv = U.reshape(-1).expand(B, Fr, -1), Vv.reshape(-1).expand(B, Fr, -1)
    jU, jV = torch.rand(U.shape, device=dev, generator=gen), torch.rand(Vv.shape, device=dev, generator=gen)
    lose = graze > 0
    keep_r = torch.rand(shp, device=dev, generator=gen) if lose else None  # _cast's grazing draw
    drop_r = torch.rand(shp, device=dev, generator=gen)
    disp_r = torch.randn(shp, device=dev, generator=gen)
    r_r = torch.rand(shp, device=dev, generator=gen)
    smear_r = torch.rand(shp, device=dev, generator=gen)
    blob_r = torch.rand(B * Fr, 1, max(2, W // 8), max(2, H // 8), device=dev, generator=gen)
    dpos, dR = err if err is not None else (None, None)
    o, d, o_t, d_t, d_ct, Rs_c, d_s = _jit(_depth_rays, True)(R, p, U, Vv, jU, jV, art["lat"], dpos, dR, c["fov"], W, H)
    mask = None if need is None else need[..., None]
    if lose:
        t, nrm = raycast(hm, o_t.unsqueeze(-2), d_t, DEPTH_RANGE[1], normals=True, mask=mask)
    else:
        t, nrm = raycast(hm, o_t.unsqueeze(-2), d_t, DEPTH_RANGE[1], mask=mask), None
    t_c = raycast(hm, o_t.unsqueeze(-2), d_ct, DEPTH_RANGE[1], mask=mask)
    ok, disp, o_r, dir_r, dist = _jit(_stereo_a, True)(
        hm,
        t,
        nrm,
        keep_r,
        drop_r,
        disp_r,
        o_t,
        d_t,
        d_s,
        Rs_c,
        body,
        dropout,
        graze,
        lose,
        art["sigma_d"],
        art["lock"],
        c["fov"],
        c["e"],
    )
    t_r = raycast(hm, o_r.unsqueeze(-2), dir_r, DEPTH_RANGE[1] + 0.1, mask=mask)
    return _jit(_stereo_b, True)(t_r, t_c, ok, disp, dist, d_s, art, r_r, smear_r, blob_r, o, d, W, H)


def _depth_rays(R, p, U, Vv, jU, jV, lat, dpos, dR, a, W: int, H: int):
    """depth_scan before its casts (two frames per robot, the newer captured between their poses), _cast's rays with the
    mount error: -> the believed mount and rays (o, d), the true origin and rays through the jittered pixels (o_t, d_t)
    and the pixel centres (d_ct), the capture attitude Rs_c and the camera-frame rays d_s."""
    o, Rs = mount(R, p, "depth")
    d_c = F.normalize(torch.stack((torch.ones_like(U), U, Vv), -1), dim=-1)
    U = U + (jU - 0.5) * 2 * a[0] / W
    Vv = Vv + (jV - 0.5) * 2 * a[1] / H
    d_s = F.normalize(torch.stack((torch.ones_like(U), U, Vv), -1), dim=-1)
    al = (lat / SCAN_DT).clamp(max=1.0)[..., None]
    p_old, R_old = torch.cat((p[:, 1:], p[:, -1:]), 1), torch.cat((R[:, 1:], R[:, -1:]), 1)
    R_c = R @ so3_exp(al * so3_log(R.transpose(-1, -2) @ R_old))
    o_c, Rs_c = mount(R_c, p + al * (p_old - p), "depth")
    o_t, d_t, d_ct = o_c, rot64(Rs_c.unsqueeze(-3), d_s), rot64(Rs_c.unsqueeze(-3), d_c)
    if dpos is not None:
        o_t = o_c + (Rs_c @ dpos[:, None, :, None]).squeeze(-1)
        Re = (Rs_c @ dR[:, None]).unsqueeze(-3)
        d_t, d_ct = rot64(Re, d_s), rot64(Re, d_c)
    return o, rot64(Rs.unsqueeze(-3), d_s), o_t, d_t, d_ct, Rs_c, d_s


def _stereo_a(
    hm, t, nrm, keep_r, drop_r, disp_r, o, d_w, d_s, Rs, body, dropout, graze, lose: bool, sigma_d, lock, a, e
):
    """depth_scan's validity and _stereo up to the right imager's shadow rays (their origin, direction and the range to
    each hit)."""
    ok = (t > DEPTH_RANGE[0]) & (drop_r > dropout)
    if lose:
        ok = (keep_r > graze * (1 - (d_w * nrm).sum(-1).abs()) ** 2) & ok
    if body is not None:
        ok = ok & ~body
    hit = o.unsqueeze(-2) + d_w * t.clamp(min=0).unsqueeze(-1)
    cos_ax = d_s[..., 0]
    z = (t * cos_ax).clamp(min=1e-3)
    disp = DEPTH_F * DEPTH_BASELINE / z
    gx = (hm(hit[..., :2] + e[0]) - hm(hit[..., :2] - e[0])) / 0.04
    gy = (hm(hit[..., :2] + e[1]) - hm(hit[..., :2] - e[1])) / 0.04
    n = F.normalize(torch.stack((-gx, -gy, torch.ones_like(gx)), -1), dim=-1)
    cos_inc = (d_w * n).sum(-1).abs()
    disp = disp + sigma_d * (1 + 2 * (1 - cos_inc)) * disp_r
    disp = (disp * lock).round() / lock
    ok = ok & (disp > 0)
    left_px = (a[0] - d_s[..., 1] / cos_ax) / (2 * a[0]) * DEPTH_STREAM_W
    ok = ok & (left_px >= disp)
    o_r = o - Rs[..., :, 1] * DEPTH_BASELINE
    to_hit = hit - o_r.unsqueeze(-2)
    dist = to_hit.norm(dim=-1).clamp(min=1e-3)
    return ok, disp, o_r, to_hit / dist.unsqueeze(-1), dist


def _stereo_b(t_r, t_c, ok, disp, dist, d_s, art: dict, r, smear_r, blob_r, o, d, W: int, H: int):
    """_stereo after the shadow rays, its draws given -> depth_scan's points and validity."""
    ok = ok & ~((t_r > 0) & (t_r < dist - 0.03))
    cos_ax = d_s[..., 0]
    z_m = DEPTH_F * DEPTH_BASELINE / disp.clamp(min=1e-3) * art["scale"]
    t_m = z_m / cos_ax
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
    smear = edge & art["edge_blend"] & (r < 0.5)
    t_m = torch.where(smear, t_m + 0.7 * smear_r * (far - t_m), t_m)
    ok = ok & ~(edge & ~art["edge_blend"] & (r < art["edge_drop"]))
    B_, F_ = t_m.shape[:2]
    blob = F.interpolate(blob_r, size=(W, H), mode="bicubic", align_corners=True).view(B_, F_, -1)
    blob = (blob - blob.mean(-1, keepdim=True)) / blob.std(-1, keepdim=True).clamp(min=1e-6)
    ok = ok & (0.5 * (1 + torch.erf(blob / math.sqrt(2))) >= art["holes"])
    if F_ > 1:
        rep = art["repeat"].clone()
        rep[:, -1] = False
        t_m = torch.where(rep[..., None], torch.cat((t_m[:, 1:], t_m[:, -1:]), 1), t_m)
        ok = torch.where(rep[..., None], torch.cat((ok[:, 1:], ok[:, -1:]), 1), ok)
    return o.unsqueeze(-2) + d * t_m.unsqueeze(-1), ok


def _stereo(hm, t, ok, o, Rs, d_w, d_s, art, W: int, H: int, a, gen=None, t_c=None, mask=None):
    """sensors._stereo with device constants, the shadow rays of frames not needed skipped, and the repeated frames
    (sensors.depth_scan's last step)."""
    dev = t.device
    hit = o.unsqueeze(-2) + d_w * t.clamp(min=0).unsqueeze(-1)
    cos_ax = d_s[..., 0]
    z = (t * cos_ax).clamp(min=1e-3)
    disp = DEPTH_F * DEPTH_BASELINE / z
    e = _const(dev)["e"]
    gx = (hm(hit[..., :2] + e[0]) - hm(hit[..., :2] - e[0])) / 0.04
    gy = (hm(hit[..., :2] + e[1]) - hm(hit[..., :2] - e[1])) / 0.04
    n = F.normalize(torch.stack((-gx, -gy, torch.ones_like(gx)), -1), dim=-1)
    cos_inc = (d_w * n).sum(-1).abs()
    disp = disp + art["sigma_d"] * (1 + 2 * (1 - cos_inc)) * torch.randn(t.shape, device=dev, generator=gen)
    disp = (disp * art["lock"]).round() / art["lock"]
    ok = ok & (disp > 0)
    left_px = (a[0] - d_s[..., 1] / cos_ax) / (2 * a[0]) * DEPTH_STREAM_W
    ok = ok & (left_px >= disp)
    o_r = o - Rs[..., :, 1] * DEPTH_BASELINE
    to_hit = hit - o_r.unsqueeze(-2)
    dist = to_hit.norm(dim=-1).clamp(min=1e-3)
    t_r = raycast(hm, o_r.unsqueeze(-2), to_hit / dist.unsqueeze(-1), DEPTH_RANGE[1] + 0.1, mask=mask)
    ok = ok & ~((t_r > 0) & (t_r < dist - 0.03))
    z_m = DEPTH_F * DEPTH_BASELINE / disp.clamp(min=1e-3) * art["scale"]
    t_m = z_m / cos_ax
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
    B_, F_ = t.shape[:2]
    blob = F.interpolate(
        torch.rand(B_ * F_, 1, max(2, W // 8), max(2, H // 8), device=dev, generator=gen),
        size=(W, H),
        mode="bicubic",
        align_corners=True,
    ).view(B_, F_, -1)
    blob = (blob - blob.mean(-1, keepdim=True)) / blob.std(-1, keepdim=True).clamp(min=1e-6)
    ok = ok & (0.5 * (1 + torch.erf(blob / math.sqrt(2))) >= art["holes"])
    if F_ > 1:
        rep = art["repeat"].clone()
        rep[:, -1] = False
        t_m = torch.where(rep[..., None], torch.cat((t_m[:, 1:], t_m[:, -1:]), 1), t_m)
        ok = torch.where(rep[..., None], torch.cat((ok[:, 1:], ok[:, -1:]), 1), ok)
    return t_m, ok


def render_scans(
    hm,
    R,
    p,
    sens: dict,
    gen=None,
    lidar_rays: int = LIDAR_RAYS,
    graze: float = 0.0,
    depth: bool = False,
    prev=None,
    jit: bool = False,
    grid=None,
) -> list:
    """sensors.render_scans for one frame per robot at run time (``prev``: its previous scan's pose; ``jit``: compiled
    arithmetic after the casts; ``grid``: lidar_scan's grid-reach cap)."""
    lidar = sens.get("lidar_noise", LIDAR_NOISE), sens.get("dropout", 0.02), sens.get("lidar_err")
    pts, ok = lidar_scan(
        hm,
        R,
        p,
        lidar_rays,
        gen,
        *lidar,
        graze,
        sens.get("arms"),
        sens.get("deskew"),
        sens.get("sweep_v"),
        jit=jit,
        grid=grid,
    )
    parts = [(pts, ok, 0)]
    if depth:
        Rd, pd, body, art = R, p, sens.get("body"), sens.get("depth_art")
        two = prev is not None and art is not None
        need = None
        if two:
            Rd, pd = torch.cat((R, prev[0][:, None]), 1), torch.cat((p, prev[1][:, None]), 1)
            art = {k: torch.cat((v, v), 1) if k in DEPTH_FRAME_KEYS else v for k, v in art.items()}
            body = None if body is None else torch.cat((body, body), 1)
            # the older frame reaches the output only where the newer one is a repeat (_stereo)
            need = torch.cat((torch.ones_like(art["repeat"][:, :1]), art["repeat"][:, :1]), 1)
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
            need=need,
            jit=jit and two,
        )
        parts.append((dpts[:, :1], dok[:, :1], 1) if two else (dpts, dok, 1))
    return parts


def voxel_features(parts: list, rig: dict, nz: int, dz: float, jit: bool = False) -> torch.Tensor:
    """lift_points + VoxelEncoder on scans ``parts`` (render_scans) of one frame per robot -> log point counts (B,
    nz, NX, NY), as VoxelEncoder lays them out. Every point adds its validity (0 or 1) at its cell and height bin:
    the same integer counts as dropping the invalid ones first."""
    B = rig["p"].shape[0]
    v = torch.zeros(B * NX * NY * nz, device=rig["p"].device)
    for pts, ok, _ in parts:
        v = _jit(_voxel_add, jit)(v, pts, ok, rig, nz, dz)
    return torch.log1p(v).view(B, NX, NY, nz).permute(0, 3, 1, 2)


def _voxel_add(v, pts, ok, rig: dict, nz: int, dz: float):
    B = pts.shape[0]
    g = to_grid_frame(pts, rig)  # (B, F, n, 3)
    inside = (
        ok
        & (g[..., 0] >= GRID_X0)
        & (g[..., 0] < GRID_X0 + NX * CELL)
        & (g[..., 1] >= GRID_Y0)
        & (g[..., 1] < GRID_Y0 + NY * CELL)
        & (g[..., 2] > H_CLAMP[0] - 0.5)
        & (g[..., 2] < H_CLAMP[1] + 0.5)
    )
    ix = ((g[..., 0] - GRID_X0) / CELL).long().clamp(0, NX - 1)
    iy = ((g[..., 1] - GRID_Y0) / CELL).long().clamp(0, NY - 1)
    b = torch.arange(B, device=g.device).view(B, *([1] * (g.dim() - 2)))
    cell = b * (NX * NY) + ix * NY + iy
    iz = ((g[..., 2] - H_CLAMP[0]) / dz).long().clamp(0, nz - 1)
    return v.index_add(0, (cell * nz + iz).reshape(-1), inside.float().reshape(-1))
