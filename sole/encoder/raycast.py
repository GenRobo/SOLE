"""Ray casting against the simulator's heightfield (Warp kernels) for the simulated head sensors.

``raycast`` marches each ray in 1 cm steps and refines the crossing by bisection on the bilinear surface, or, on the
simulator's own surface (``terrain.INTERP == "tri"``: two triangles per cell), finds the exact first hit by walking the
cells the ray crosses (a march in steps skips thin slats and stone corners). ``raycast_masked`` is the same cast on
torch's current CUDA stream (CUDA graphs capture it) for a subset of rays, each optionally capped in range: the batched
scans of the training loop (``fastscan``) use it.

On the simulator's surface the walk skips what cannot be hit: ``peaks`` holds the highest sample of every block of 4 x 4
and 16 x 16 cells, and a ray that stays above a block's peak crosses the block in one step (maximum mipmaps, Tevs et al.
2008). Only cells whose block the ray dips into are tested, with the same arithmetic as in the plain walk, so the hit
is the same number.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import warp as wp

import sole.terrain.terrain as terrain

BLOCKS = (4, 16)  # cells across the two sizes of blocks whose peaks the walk reads (each a multiple of the last)
PEAK_MARGIN = 1.0e-4  # [m] a ray skips a block only when it stays this far above the block's peak (rounding)
RANGE_MAX = 4.0  # [m] rays are cast this far: farther returns fall outside the map grid
# in the Warp functions below, float(x) / int(x) declares a variable the loop may change (a bare literal is a constant)


@wp.func
def _hf(
    h: wp.array2d[float], x0: float, y0: float, dx: float, dy: float, void_z: float, x: float, y: float, tri: int
) -> float:
    u = (x - x0) / dx
    v = (y - y0) / dy
    ncol = h.shape[1]
    nrow = h.shape[0]
    if u < 0.0 or v < 0.0 or u > float(ncol - 1) or v > float(nrow - 1):
        return void_z
    u = wp.min(u, float(ncol) - 1.001)
    v = wp.min(v, float(nrow) - 1.001)
    c0 = int(u)
    r0 = int(v)
    fu = u - float(c0)
    fv = v - float(r0)
    if tri != 0:  # the simulator's surface: two triangles split along the cell's (x0, y0)-(x1, y1) diagonal
        if fv > fu:
            return h[r0, c0] + fv * (h[r0 + 1, c0] - h[r0, c0]) + fu * (h[r0 + 1, c0 + 1] - h[r0 + 1, c0])
        return h[r0, c0] + fu * (h[r0, c0 + 1] - h[r0, c0]) + fv * (h[r0 + 1, c0 + 1] - h[r0, c0 + 1])
    return (h[r0, c0] * (1.0 - fu) + h[r0, c0 + 1] * fu) * (1.0 - fv) + (
        h[r0 + 1, c0] * (1.0 - fu) + h[r0 + 1, c0 + 1] * fu
    ) * fv


@wp.func
def _tri_gap(
    h: wp.array2d[float],
    r: int,
    c: int,
    au: float,
    bu: float,
    av: float,
    bv: float,
    oz: float,
    dz: float,
    t: float,
    upper: int,
) -> float:
    """Ray height minus the plane of cell (r, c)'s triangle (upper: v > u) at range t (local u = au + bu t, v = av +
    bv t)."""
    u = au + bu * t
    v = av + bv * t
    z = float(0.0)  # noqa: UP018
    if upper != 0:
        z = h[r, c] + v * (h[r + 1, c] - h[r, c]) + u * (h[r + 1, c + 1] - h[r + 1, c])
    else:
        z = h[r, c] + u * (h[r, c + 1] - h[r, c]) + v * (h[r + 1, c + 1] - h[r, c + 1])
    return oz + t * dz - z


def block_peaks(h: torch.Tensor, n: int) -> torch.Tensor:
    """The highest sample of every n x n block of cells of the heightfield ``h`` (rows, columns), the samples on the
    block's far edges included (a cell's surface lies between its four corners)."""
    pr, pc = (-(k - 1) % n for k in h.shape)  # whole blocks over the last cells
    x = F.pad(h[None, None], (0, pc, 0, pr), value=-1.0e30)
    return F.max_pool2d(x, n + 1, stride=n)[0, 0].contiguous()


def peaks(hm) -> tuple[torch.Tensor, torch.Tensor]:
    """``block_peaks`` of ``hm`` at BLOCKS, made once per height map (kept on it; ``hm.h`` is not changed in place)."""
    if getattr(hm, "_peaks_of", None) is not hm.h:
        a = block_peaks(hm.h, BLOCKS[0])
        hm._peaks = (a, block_peaks(hm.h, BLOCKS[1]))
        hm._peaks_of = hm.h
    return hm._peaks


@wp.func
def _climb(c: int, r: int, ux: int, uy: int) -> int:
    """After a step into cell (r, c): 2 or 1 where the ray may just have entered a block of that size, else 0."""
    n1 = wp.static(BLOCKS[0])
    n2 = wp.static(BLOCKS[1])
    fc = c + 1 - ux  # the first cell of a block on the way: a multiple of its size, or one less going down
    fr = r + 1 - uy
    if fc % n2 == 0 or fr % n2 == 0:
        return 2
    if fc % n1 == 0 or fr % n1 == 0:
        return 1
    return 0


@wp.func
def _peak(p1: wp.array2d[float], p2: wp.array2d[float], level: int, r: int, c: int) -> float:
    if level == 2:
        return p2[r, c]
    return p1[r, c]


@wp.func
def _edge_t(i: int, up: int, x0: float, dx: float, o: float, d: float) -> float:
    """The range at which a ray crosses the far edge of cell ``i`` along one axis (``up``: it moves to higher cells)."""
    if up != 0:
        return (x0 + float(i) * dx + dx - o) / d
    return (x0 + float(i) * dx - o) / d


@wp.func
def _tri_hit(
    h: wp.array2d[float],
    p1: wp.array2d[float],
    p2: wp.array2d[float],
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    void_z: float,
    o: wp.vec3,
    d: wp.vec3,
    tmin: float,
    tmax: float,
) -> float:
    """The exact first hit of one ray on the simulator's surface (two triangles per cell, terrain.tri_raycast_np),
    walking the cells the ray crosses; off the field a floor at void_z. -1: no hit."""
    nr = h.shape[0]
    nc = h.shape[1]
    x1 = x0 + float(nc - 1) * dx
    y1 = y0 + float(nr - 1) * dy
    ta = tmin
    tb = tmax
    if d[0] != 0.0:
        a = (x0 - o[0]) / d[0]
        b = (x1 - o[0]) / d[0]
        ta = wp.max(ta, wp.min(a, b))
        tb = wp.min(tb, wp.max(a, b))
    elif o[0] < x0 or o[0] > x1:
        tb = ta - 1.0
    if d[1] != 0.0:
        a = (y0 - o[1]) / d[1]
        b = (y1 - o[1]) / d[1]
        ta = wp.max(ta, wp.min(a, b))
        tb = wp.min(tb, wp.max(a, b))
    elif o[1] < y0 or o[1] > y1:
        tb = ta - 1.0
    on = ta <= tb
    tv = float(1.0e30)  # noqa: UP018
    if d[2] < 0.0:
        tv = (void_z - o[2]) / d[2]
    if tv >= tmin and tv <= tmax and ((not on) or tv < ta):
        return tv
    hit = float(-1.0)  # noqa: UP018
    if on:
        t0 = ta
        c = wp.clamp(int(wp.floor((o[0] + (t0 + 1.0e-6) * d[0] - x0) / dx)), 0, nc - 2)
        r = wp.clamp(int(wp.floor((o[1] + (t0 + 1.0e-6) * d[1] - y0) / dy)), 0, nr - 2)
        ux = int(d[0] > 0.0)
        uy = int(d[1] > 0.0)
        level = int(2)  # noqa: UP018
        while hit < 0.0:
            if level > 0:  # the block of cells around (r, c): cross it at once if the ray stays above its peak
                n = wp.where(level == 2, wp.static(BLOCKS[1]), wp.static(BLOCKS[0]))
                bc = c // n
                br = r // n
                top = _peak(p1, p2, level, br, bc)
                ec = wp.where(ux != 0, wp.min(bc * n + n, nc - 1) - 1, bc * n)  # the block's last cell on the way
                er = wp.where(uy != 0, wp.min(br * n + n, nr - 1) - 1, br * n)
                bx = float(1.0e30)  # noqa: UP018
                by = float(1.0e30)  # noqa: UP018
                if d[0] != 0.0:
                    bx = _edge_t(ec, ux, x0, dx, o[0], d[0])
                if d[1] != 0.0:
                    by = _edge_t(er, uy, y0, dy, o[1], d[1])
                be = wp.min(wp.min(bx, by), tb)
                if o[2] + d[2] * wp.where(d[2] < 0.0, be, t0) <= top + PEAK_MARGIN:
                    level = level - 1
                    continue
                if be >= tb - 1.0e-6:
                    break
                qc = wp.clamp(int(wp.floor((o[0] + be * d[0] - x0) / dx)), bc * n, wp.min(bc * n + n, nc - 1) - 1)
                qr = wp.clamp(int(wp.floor((o[1] + be * d[1] - y0) / dy)), br * n, wp.min(br * n + n, nr - 1) - 1)
                if bx <= by + 1.0e-6:
                    qc = wp.where(ux != 0, ec + 1, ec - 1)
                if by <= bx + 1.0e-6:
                    qr = wp.where(uy != 0, er + 1, er - 1)
                c = qc
                r = qr
                if c < 0 or c > nc - 2 or r < 0 or r > nr - 2:
                    break
                t0 = be
                level = 2
                continue
            xc = x0 + float(c) * dx
            yc = y0 + float(r) * dy
            tx = float(1.0e30)  # noqa: UP018
            ty = float(1.0e30)  # noqa: UP018
            if d[0] > 0.0:
                tx = (xc + dx - o[0]) / d[0]
            elif d[0] < 0.0:
                tx = (xc - o[0]) / d[0]
            if d[1] > 0.0:
                ty = (yc + dy - o[1]) / d[1]
            elif d[1] < 0.0:
                ty = (yc - o[1]) / d[1]
            s1 = wp.min(wp.min(tx, ty), tb)
            au = (o[0] - xc) / dx
            bu = d[0] / dx
            av = (o[1] - yc) / dy
            bv = d[1] / dy
            sm = s1
            if bu != bv:
                td = -(au - av) / (bu - bv)  # where the ray crosses the cell's diagonal u = v
                if td > t0 and td < s1:
                    sm = td
            for k in range(2):  # each side of the diagonal: the gap to its plane is linear in t
                lo = t0
                hi = sm
                if k == 1:
                    lo = sm
                    hi = s1
                if hit < 0.0 and hi > lo:
                    mid = 0.5 * (lo + hi)
                    upper = int(0)  # noqa: UP018
                    if av + bv * mid > au + bu * mid:
                        upper = 1
                    g0 = _tri_gap(h, r, c, au, bu, av, bv, o[2], d[2], lo, upper)
                    g1 = _tri_gap(h, r, c, au, bu, av, bv, o[2], d[2], hi, upper)
                    if g0 <= 0.0:
                        hit = lo
                    elif g1 <= 0.0:
                        hit = lo + (hi - lo) * g0 / (g0 - g1)
            if hit >= 0.0 or s1 >= tb - 1.0e-6:
                break
            if tx <= ty + 1.0e-6:
                if d[0] > 0.0:
                    c = c + 1
                else:
                    c = c - 1
            if ty <= tx + 1.0e-6:
                if d[1] > 0.0:
                    r = r + 1
                else:
                    r = r - 1
            if c < 0 or c > nc - 2 or r < 0 or r > nr - 2:
                break
            t0 = s1
            level = _climb(c, r, ux, uy)
    if hit < 0.0 and on and tv >= tmin and tv <= tmax and tv > tb:
        hit = tv
    return hit


def _peaks_or_none(hm):
    """``peaks`` where the cast reads them (the simulator's surface), else two empty arrays."""
    if terrain.INTERP == "tri":
        return peaks(hm)
    e = hm.h.new_zeros(1, 1)
    return e, e


@wp.kernel
def _raycast(
    h: wp.array2d[float],
    p1: wp.array2d[float],
    p2: wp.array2d[float],
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    void_z: float,
    origin: wp.array[wp.vec3],
    dirs: wp.array[wp.vec3],
    tmin: float,
    tmax: float,
    step: float,
    want_n: int,
    tri: int,
    t_out: wp.array[float],
    n_out: wp.array[wp.vec3],
):
    i = wp.tid()
    o = origin[i]
    d = dirs[i]
    t = tmin
    prev = tmin
    hit = float(-1.0)  # noqa: UP018
    if tri != 0:
        hit = _tri_hit(h, p1, p2, x0, y0, dx, dy, void_z, o, d, tmin, tmax)
        t = tmax + 1.0
    while t <= tmax:
        p = o + d * t
        if p[2] <= _hf(h, x0, y0, dx, dy, void_z, p[0], p[1], tri):
            lo = prev
            hi = t
            for _ in range(8):  # 1 cm march / 2^8
                mid = 0.5 * (lo + hi)
                q = o + d * mid
                if q[2] <= _hf(h, x0, y0, dx, dy, void_z, q[0], q[1], tri):
                    hi = mid
                else:
                    lo = mid
            hit = hi
            break
        prev = t
        t = t + step
    t_out[i] = hit
    if want_n != 0:  # surface normal at the hit (2 cm central differences)
        q = o + d * wp.max(hit, 0.0)
        gx = (
            _hf(h, x0, y0, dx, dy, void_z, q[0] + 0.02, q[1], tri)
            - _hf(h, x0, y0, dx, dy, void_z, q[0] - 0.02, q[1], tri)
        ) / 0.04
        gy = (
            _hf(h, x0, y0, dx, dy, void_z, q[0], q[1] + 0.02, tri)
            - _hf(h, x0, y0, dx, dy, void_z, q[0], q[1] - 0.02, tri)
        ) / 0.04
        n_out[i] = wp.normalize(wp.vec3(-gx, -gy, 1.0))


def raycast(
    hm,
    origin: torch.Tensor,
    dirs: torch.Tensor,
    tmax: float = RANGE_MAX,
    tmin: float = 0.05,
    step: float = 0.01,
    normals: bool = False,
):
    """Distance along unit ``dirs`` (..., 3) from ``origin`` (..., 3) to the heightfield ``hm``, -1 for no hit; with
    ``normals`` also the surface normal there (..., 3)."""
    wp.init()  # no-op once initialised
    shape = dirs.shape[:-1]
    o = origin.expand_as(dirs).reshape(-1, 3).contiguous().float()
    d = dirs.reshape(-1, 3).contiguous().float()
    t = torch.empty(o.shape[0], device=d.device)
    n = torch.empty(o.shape[0] if normals else 1, 3, device=d.device)
    h = hm.h.contiguous()
    wp.launch(
        _raycast,
        dim=o.shape[0],
        device=str(d.device),
        inputs=[
            wp.from_torch(h),
            *(wp.from_torch(p) for p in _peaks_or_none(hm)),
            float(hm.x0),
            float(hm.y0),
            float(hm.dx),
            float(hm.dy),
            float(hm.void),
            wp.from_torch(o, dtype=wp.vec3),
            wp.from_torch(d, dtype=wp.vec3),
            tmin,
            tmax,
            step,
            int(normals),
            int(terrain.INTERP == "tri"),
        ],
        outputs=[wp.from_torch(t), wp.from_torch(n, dtype=wp.vec3)],
    )
    return (t.view(shape), n.view(*shape, 3)) if normals else t.view(shape)


@wp.kernel
def _raycast_masked(
    h: wp.array2d[float],
    p1: wp.array2d[float],
    p2: wp.array2d[float],
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    void_z: float,
    origin: wp.array[wp.vec3],
    dirs: wp.array[wp.vec3],
    mask: wp.array[wp.uint8],
    tmin: float,
    tmax_all: float,
    tcap: wp.array[float],
    use_cap: int,
    step: float,
    want_n: int,
    tri: int,
    t_out: wp.array[float],
    n_out: wp.array[wp.vec3],
):
    """_raycast, skipping rays whose ``mask`` is 0 (range -1, normal up), each cast no farther than ``tcap``."""
    i = wp.tid()
    tmax = tmax_all
    if use_cap != 0:
        tmax = wp.min(tmax_all, tcap[i])
    if mask[i] == wp.uint8(0):
        t_out[i] = -1.0
        if want_n != 0:
            n_out[i] = wp.vec3(0.0, 0.0, 1.0)
        return
    o = origin[i]
    d = dirs[i]
    t = tmin
    prev = tmin
    hit = float(-1.0)  # noqa: UP018
    if tri != 0:
        hit = _tri_hit(h, p1, p2, x0, y0, dx, dy, void_z, o, d, tmin, tmax)
        t = tmax + 1.0
    while t <= tmax:
        p = o + d * t
        if p[2] <= _hf(h, x0, y0, dx, dy, void_z, p[0], p[1], tri):
            lo = prev
            hi = t
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                q = o + d * mid
                if q[2] <= _hf(h, x0, y0, dx, dy, void_z, q[0], q[1], tri):
                    hi = mid
                else:
                    lo = mid
            hit = hi
            break
        prev = t
        t = t + step
    t_out[i] = hit
    if want_n != 0:
        q = o + d * wp.max(hit, 0.0)
        gx = (
            _hf(h, x0, y0, dx, dy, void_z, q[0] + 0.02, q[1], tri)
            - _hf(h, x0, y0, dx, dy, void_z, q[0] - 0.02, q[1], tri)
        ) / 0.04
        gy = (
            _hf(h, x0, y0, dx, dy, void_z, q[0], q[1] + 0.02, tri)
            - _hf(h, x0, y0, dx, dy, void_z, q[0], q[1] - 0.02, tri)
        ) / 0.04
        n_out[i] = wp.normalize(wp.vec3(-gx, -gy, 1.0))


def raycast_masked(
    hm,
    origin: torch.Tensor,
    dirs: torch.Tensor,
    tmax: float = RANGE_MAX,
    tmin: float = 0.05,
    step: float = 0.01,
    normals: bool = False,
    mask: torch.Tensor | None = None,
    tcap: torch.Tensor | None = None,
):
    """``raycast`` on torch's current stream (it orders with the torch work around it, and CUDA graphs capture it).
    ``mask`` (dirs' batch shape, bool): only these rays are cast (the others: -1); ``tcap`` (dirs' batch shape): each
    ray cast to at most this range (a hit beyond it: -1)."""
    wp.init()
    if mask is None:
        mask = torch.ones(dirs.shape[:-1], dtype=torch.bool, device=dirs.device)
    shape = dirs.shape[:-1]
    o = origin.expand_as(dirs).reshape(-1, 3).contiguous().float()
    d = dirs.reshape(-1, 3).contiguous().float()
    m = mask.expand(shape).reshape(-1).contiguous().view(torch.uint8)
    cap = d[:, 0] if tcap is None else tcap.expand(shape).reshape(-1).contiguous().float()
    t = torch.empty(o.shape[0], device=d.device)
    n = torch.empty(o.shape[0] if normals else 1, 3, device=d.device)
    h = hm.h.contiguous()
    stream = (
        wp.stream_from_torch(torch.cuda.current_stream(d.device)) if d.is_cuda else None
    )  # no wait on Warp's own stream
    wp.launch(
        _raycast_masked,
        dim=o.shape[0],
        device=str(d.device),
        stream=stream,
        inputs=[
            wp.from_torch(h),
            *(wp.from_torch(p) for p in _peaks_or_none(hm)),
            float(hm.x0),
            float(hm.y0),
            float(hm.dx),
            float(hm.dy),
            float(hm.void),
            wp.from_torch(o, dtype=wp.vec3),
            wp.from_torch(d, dtype=wp.vec3),
            wp.from_torch(m, dtype=wp.uint8),
            tmin,
            tmax,
            wp.from_torch(cap),
            int(tcap is not None),
            step,
            int(normals),
            int(terrain.INTERP == "tri"),
        ],
        outputs=[wp.from_torch(t), wp.from_torch(n, dtype=wp.vec3)],
    )
    return (t.view(shape), n.view(*shape, 3)) if normals else t.view(shape)
