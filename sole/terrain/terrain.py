"""Locomotion terrain: 8 m tiles of 34 kinds in rows of rising difficulty, and lookups of its heights.

Training uses the "complex" set (21 kinds): flat, rough, stairs up and down, ring gaps, stepping stones, slopes,
hurdles, rubble, rocks, irregular stairs, mixed bands (the base and realistic kinds) and the complex kinds
(``COMPLEX_KINDS``: randomized stones and pegs, stairs, gaps, beams, boulders, slats, ridges, scattered objects and
Voronoi patchworks of them). The benchmark's "all" set adds 13 held-out kinds from ETH's AME-2 and Watch Your Step
terrains (``ETH_KINDS``: climbs, drops, a wide gap, a balance beam, posts, pallets, ...). The foot drops use the
"realistic" and "complex_only" sets.

Every tile is a height field, so Isaac Lab tags it for Newton, which collides against it as a native MuJoCo heightfield.
Each tile has a 2 m platform at its centre (the spawn point) and its outer edge at z = 0, so neighbouring tiles meet
without cliffs; stair tiles shift the centre platform instead. Gaps and stones sit over a pit ``PIT_DEPTH`` deep.

:class:`HeightMap` reads the heightfield back from the Newton model, so the height lookups of rewards, features, labels
and sensors match what the simulator collides with. :func:`pit_floor_map` marks the pit floors of the held-out tiles
with the level they were cut from, :func:`kind_tile_map` the tiles of given kinds.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import zlib
from dataclasses import MISSING

import newton
import numpy as np
import torch
import torch.nn.functional as F
from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh, to_discrete_units
from isaaclab.utils import configclass
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import maximum_filter

# Isaac Lab rasterizes the terrain mesh with Newton's default cap of 4096 cells per axis: the realistic set (26
# columns, 212 m) came out at 5.2 cm across the columns, blurring hurdle bars and stair edges along y
MAX_HFIELD_CELLS = 16384
_create_from_mesh = newton.Heightfield.create_from_mesh
# the terrain cache entry (set_terrain_cache) the next rasterization of a terrain mesh reads ("heights" in it: a stored
# terrain) or completes and saves (a terrain just generated); set by LocoTerrainGenerator, taken by the next conversion
_HF_PENDING: dict = {}


def _create_from_mesh_uncapped(mesh, resolution, *, max_cells_per_axis: int = MAX_HFIELD_CELLS):
    entry = _HF_PENDING.pop("entry", None)
    if entry is None:
        return _create_from_mesh(mesh, resolution, max_cells_per_axis=max_cells_per_axis)
    # Newton's create_from_mesh imports its rasterizer when called: swap it for the stored grid (or record it), so the
    # Heightfield and its placement are built from it by Newton's own code, as from a fresh rasterization
    from newton._src.utils import heightfield as nhf

    raster = nhf.rasterize_mesh_to_heightfield

    def stored(mesh_, res, *, max_cells_per_axis: int):
        if (float(res), int(max_cells_per_axis)) != (float(entry["resolution"]), int(entry["max_cells"])):
            raise RuntimeError(
                f"terrain cache {entry['path']}: rasterized at {entry['resolution']} m / {entry['max_cells']} cells, "
                f"asked {res} / {max_cells_per_axis}"
            )
        return entry["heights"], tuple(float(b) for b in entry["bounds"])

    def record(mesh_, res, *, max_cells_per_axis: int):
        heights, bounds = raster(mesh_, res, max_cells_per_axis=max_cells_per_axis)
        _save_terrain_cache(entry, heights, bounds, res, max_cells_per_axis)
        return heights, bounds

    nhf.rasterize_mesh_to_heightfield = stored if "heights" in entry else record
    try:
        return _create_from_mesh(mesh, resolution, max_cells_per_axis=max_cells_per_axis)
    finally:
        nhf.rasterize_mesh_to_heightfield = raster


newton.Heightfield.create_from_mesh = staticmethod(_create_from_mesh_uncapped)

# ModelBuilder.finalize also triangulates every heightfield into a closed wp.Mesh with a BVH, kept for the model's
# lifetime and read only by Newton's own ray casts (camera sensors, viewer picking): contacts use the elevation grid,
# our sensors ray-march HeightMap. For our maps (20-35 M cells) it peaks at ~1 KB per cell while the BVH builds (the
# 32-column complex set ran out of a 32 GB GPU), so finalize gets a 2 x 2 stand-in with the same bounds.
_create_heightfield = newton.Mesh.create_heightfield
_finalize = newton.ModelBuilder.finalize


def _bounds_only_heightfield(heightfield, **kwargs):
    lo, hi = float(np.min(heightfield)), float(np.max(heightfield))
    return _create_heightfield(heightfield=np.array([[lo, hi], [hi, lo]], dtype=np.float32), **kwargs)


def _finalize_without_hfield_mesh(self, *args, **kwargs):
    newton.Mesh.create_heightfield = staticmethod(_bounds_only_heightfield)
    try:
        return _finalize(self, *args, **kwargs)
    finally:
        newton.Mesh.create_heightfield = staticmethod(_create_heightfield)


newton.ModelBuilder.finalize = _finalize_without_hfield_mesh

PIT_DEPTH = 1.0
TILE = 8.0
PLATFORM = 2.0
EDGE = 0.3  # solid rim at every tile edge (gaps / stones)


def _lerp(r: tuple[float, float], t: float) -> float:
    return r[0] + t * (r[1] - r[0])


def _lerp2(r: tuple[tuple[float, float], tuple[float, float]], t: float) -> tuple[float, float]:
    """A (low, high) range interpolated from its value at difficulty 0 to its value at 1."""
    return _lerp((r[0][0], r[1][0]), t), _lerp((r[0][1], r[1][1]), t)


TILE_LOG: list[tuple[str, float, int, float]] = []  # (kind, difficulty, draws, share of directions crossable)
_PRIORS: dict = {}
# pit-rim map (W, L) of the tile _tile drew last ("tile", None for kinds without one) and of the one loco_heights kept
# ("kept"), for LocoTerrainGenerator: on each pit floor the level of the ground it was cut from, -inf on ground
_PIT: dict = {"tile": None, "kept": None}


def loco_heights(difficulty: float, cfg: LocoTerrainCfg):
    """Height field (int16, vertical_scale units) and spawn origin of one tile; ``loco_terrain`` meshes it. With
    ``cfg.crossable_prior`` (a label-model file) a tile that sole.terrain.crossable can cross in fewer than
    ``cfg.crossable_min`` of its walking directions is drawn again (up to ``cfg.crossable_tries`` draws, else the most
    crossable one is kept): no impossible tiles. Not all directions: that redrew most patchwork and the pit variants of
    stones_rand, the tough tiles with a blocked direction or two. DESIGNED_KINDS are never redrawn."""
    if not cfg.crossable_prior or cfg.kind in DESIGNED_KINDS:
        out = _tile(difficulty, cfg, 0)
        _PIT["kept"] = _PIT["tile"]
        return out
    import sole.terrain.crossable as crossable  # imports this module's HeightMap
    from sole.affordance.label_model import load_label_model

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg.crossable_prior not in _PRIORS:
        _PRIORS[cfg.crossable_prior] = load_label_model(cfg.crossable_prior, dev)
    # the label model's 4 cm patch cannot resolve slat gaps: S flickers from slat to slat, so no placement margin there
    precision = 0 if cfg.kind == "slats" else crossable.PRECISION
    best = None
    for draw in range(cfg.crossable_tries):
        heights, origin = _tile(difficulty, cfg, draw)
        ok, _ = crossable.crossable(
            heights.astype(np.float32) * cfg.vertical_scale,
            cfg.horizontal_scale,
            cfg.platform_width / 2,
            _PRIORS[cfg.crossable_prior],
            dev,
            precision=precision,
        )
        if best is None or ok.mean() > best[0]:
            best = (float(ok.mean()), heights, origin, _PIT["tile"])
        if ok.mean() >= cfg.crossable_min:
            break
    TILE_LOG.append((cfg.kind, difficulty, draw + 1, best[0]))
    _PIT["kept"] = best[3]
    return best[1], best[2]


def log_tiles(log: list) -> None:
    """Print, per kind, how many tiles were drawn again to be crossable (TILE_LOG) and the least crossable one kept."""
    by: dict[str, list] = {}
    for k, _, draws, frac in log:
        b = by.setdefault(k, [0, 0, 1.0])
        b[0], b[1], b[2] = b[0] + 1, b[1] + (draws > 1), min(b[2], frac)
    redrawn = [f"{k} {r}/{t} (least crossable kept: {w:.0%} of directions)" for k, (t, r, w) in by.items() if r]
    print(f"crossable terrain: {len(log)} tiles; redrawn: " + (", ".join(redrawn) or "none"), flush=True)


def _tile(difficulty: float, cfg: LocoTerrainCfg, draw: int):
    # Isaac Lab seeds only its own generator (kind and difficulty of each tile); the tile itself draws from numpy's
    # global state, which nothing seeds: seed it per tile so a terrain seed gives the same terrain every run (a redrawn
    # tile adds its draw; the first draw is the tile the terrain had before redraws)
    if getattr(cfg, "seed", None) is not None:
        np.random.seed(zlib.crc32((f"{cfg.seed}/{cfg.kind}/{difficulty!r}" + (f"/{draw}" if draw else "")).encode()))
    _PIT["tile"] = None
    s, vs = cfg.horizontal_scale, cfg.vertical_scale
    W, L = to_discrete_units(cfg.size[0], s), to_discrete_units(cfg.size[1], s)
    x = np.arange(W)[:, None] * s
    y = np.arange(L)[None, :] * s
    cx, cy = 0.5 * (W - 1) * s, 0.5 * (L - 1) * s
    cheb = np.maximum(np.abs(x - cx), np.abs(y - cy))  # square rings around the centre
    half = 0.5 * min(cfg.size)
    hp = 0.5 * cfg.platform_width
    z = np.zeros((W, L))
    origin_z = 0.0
    k = cfg.kind
    if k == "flat":
        pass
    elif k == "rough":
        amp = _lerp(cfg.rough_range, difficulty)
        n = max(2, int(round(cfg.rough_cell / s)))
        coarse = np.random.uniform(-amp, amp, (W // n + 2, L // n + 2))
        z = np.kron(coarse, np.ones((n, n)))[:W, :L]
        z[cheb <= hp] = 0.0
    elif k in ("stairs_up", "stairs_down"):
        h = _lerp(cfg.step_height_range, difficulty)
        w = np.random.uniform(*cfg.step_width_range)
        n_steps = int((half - hp - EDGE) / w)
        ring = np.clip(np.floor((cheb - hp) / w) + 1, 0, n_steps)
        if k == "stairs_up":  # rises walking outward; centre is the low point
            z = (ring - n_steps) * h
        else:  # descends walking outward; centre is the high point
            z = (n_steps - ring) * h
        origin_z = float(z[W // 2, L // 2])
    elif k == "gaps":
        g = _lerp(cfg.gap_width_range, difficulty)
        w = np.random.uniform(*cfg.gap_solid_range)
        r = cheb - hp
        phase = np.mod(r, w + g)
        z = np.where((r > 0) & (phase >= w), -PIT_DEPTH, 0.0)
        z[cheb >= half - EDGE] = 0.0
    elif k == "stones":
        size = _lerp(cfg.stone_size_range, difficulty)
        gap = _lerp(cfg.stone_gap_range, difficulty)
        pitch = size + gap
        z = np.full((W, L), -PIT_DEPTH)
        jit = cfg.stone_jitter * difficulty
        hj = cfg.stone_height_jitter * difficulty
        n = int(np.ceil(half / pitch)) + 1
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                sx = cx + i * pitch + np.random.uniform(-jit, jit)
                sy = cy + j * pitch + np.random.uniform(-jit, jit)
                m = (np.abs(x - sx) <= size / 2) & (np.abs(y - sy) <= size / 2)
                z[m] = np.random.uniform(-hj, hj)
        z[cheb <= hp] = 0.0
        z[cheb >= half - EDGE] = 0.0
    elif k == "slopes":  # a ramp up or down to the rim, rough on its face
        run = half - EDGE - hp
        tan = np.tan(np.deg2rad(_lerp(cfg.slope_deg_range, difficulty)))
        t = np.clip(cheb - hp, 0.0, run)
        z = (t - run) * tan if np.random.rand() < 0.5 else (run - t) * tan
        z = z + _blocky_noise(W, L, s, cfg.rough_cell, cfg.slope_rough * difficulty) * (
            (cheb > hp) & (cheb < half - EDGE)
        )
        origin_z = float(z[W // 2, L // 2])
    elif k == "hurdles":  # square-ring bars to step over: the swing path matters, not the footfall
        h = _lerp(cfg.hurdle_height_range, difficulty)
        th, sp = np.random.uniform(*cfg.hurdle_thick_range), np.random.uniform(*cfg.hurdle_spacing_range)
        r = cheb - hp - 0.4
        z = np.where((r > 0) & (np.mod(r, sp) < th) & (cheb < half - EDGE), h, 0.0)
    elif k == "rubble":  # overlapping random boxes
        hmax = _lerp(cfg.rubble_height_range, difficulty)
        for _ in range(int(cfg.rubble_density * (2 * half) ** 2)):
            bx, by = np.random.uniform(0, W * s), np.random.uniform(0, L * s)
            sx, sy = np.random.uniform(*cfg.rubble_size_range, 2)
            m = (np.abs(x - bx) <= sx / 2) & (np.abs(y - by) <= sy / 2)
            z[m] = np.maximum(z[m], np.random.uniform(0.3 * hmax, hmax))
        z[cheb <= hp] = 0.0
        z[cheb >= half - EDGE] = 0.0
    elif k == "rocks":  # stepping stones at different heights with tilted tops
        size, gap = _lerp(cfg.rock_size_range, difficulty), _lerp(cfg.rock_gap_range, difficulty)
        hj = _lerp(cfg.rock_height_range, difficulty)
        tilt = np.tan(np.deg2rad(_lerp(cfg.rock_tilt_range, difficulty)))
        pitch, jit = size + gap, 0.08 * difficulty
        z = np.full((W, L), -PIT_DEPTH)
        n = int(np.ceil(half / pitch)) + 1
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                sx = cx + i * pitch + np.random.uniform(-jit, jit)
                sy = cy + j * pitch + np.random.uniform(-jit, jit)
                m = (np.abs(x - sx) <= size / 2) & (np.abs(y - sy) <= size / 2)
                h0, gx, gy = np.random.uniform(-hj, hj), np.random.uniform(-tilt, tilt), np.random.uniform(-tilt, tilt)
                z = np.where(m, h0 + gx * (x - sx) + gy * (y - sy), z)
        z[cheb <= hp] = 0.0
        z[cheb >= half - EDGE] = 0.0
    elif k == "stairs_irregular":  # uneven risers and treads, up or down
        h = _lerp(cfg.irr_step_height_range, difficulty)
        lo, hi = _lerp(cfg.irr_tread_min_range, difficulty), _lerp(cfg.irr_tread_max_range, difficulty)
        edges, rises = [0.0], [0.0]
        while edges[-1] < half - EDGE - hp:
            edges.append(edges[-1] + np.random.uniform(lo, hi))
            rises.append(rises[-1] + h * np.random.uniform(0.7, 1.3))
        edges, rises = np.array(edges[:-1]), np.array(rises[:-1])
        ring = np.searchsorted(edges, np.clip(cheb - hp, 0.0, None), side="right") - 1
        ring = np.where(cheb > hp, ring + 1, 0).clip(0, len(rises) - 1)
        top = rises[-1]
        z = rises[ring] - top if np.random.rand() < 0.5 else top - rises[ring]
        origin_z = float(z[W // 2, L // 2])
    elif k == "mixed":  # concentric bands of random features: the transitions are the test
        z, origin_z = _mixed_bands(difficulty, cfg, x, y, cheb, hp, half, s, W, L)
    elif k in COMPLEX_KINDS:
        z, origin_z = _complex(k, difficulty, cfg, x, y, cheb, hp, half, s, W, L, cx, cy)
    elif k in ETH_KINDS:
        z, origin_z, _PIT["tile"] = _eth(k, difficulty, cfg, x, y, cheb, hp, half, s, W, L, cx, cy)
    else:
        raise ValueError(k)
    heights = np.rint(z / vs).astype(np.int16)
    origin = np.array([cx, cy, origin_z])
    return heights, origin


loco_terrain = height_field_to_mesh(loco_heights)


def _blocky_noise(W: int, L: int, s: float, cell: float, amp: float) -> np.ndarray:
    if amp <= 0:
        return np.zeros((W, L))
    n = max(2, int(round(cell / s)))
    return np.kron(np.random.uniform(-amp, amp, (W // n + 2, L // n + 2)), np.ones((n, n)))[:W, :L]


MIXED_FEATURES = ("flat", "curb_up", "curb_down", "slope_up", "slope_down", "gap", "stones", "hurdle", "rubble")


def _mixed_bands(d: float, cfg: LocoTerrainCfg, x, y, cheb, hp, half, s, W, L):
    """Square bands from the platform to the rim, each a random feature on a running base height; the tile is
    shifted so the rim sits at z = 0 (neighbouring tiles meet without cliffs)."""
    z = np.zeros((W, L))
    r = cheb - hp
    base, r0 = 0.0, 0.0
    outer = half - EDGE - hp
    while r0 < outer:
        w = min(np.random.uniform(*cfg.mixed_band_range), outer - r0)
        band = (r > r0) & (r <= r0 + w)
        f = MIXED_FEATURES[np.random.randint(len(MIXED_FEATURES))]
        if f in ("curb_up", "curb_down"):
            base += (1 if f == "curb_up" else -1) * _lerp(cfg.mixed_curb_range, d)
            z[band] = base
        elif f in ("slope_up", "slope_down"):
            tan = np.tan(np.deg2rad(_lerp(cfg.slope_deg_range, d)))
            sign = 1 if f == "slope_up" else -1
            z[band] = base + sign * tan * (r[band] - r0)
            base += sign * tan * w
        elif f == "gap":  # a ditch in the middle of the band
            gw = min(_lerp(cfg.gap_width_range, d), 0.8 * w)
            z[band] = base
            z[band & (np.abs(r - (r0 + w / 2)) < gw / 2)] = base - PIT_DEPTH
        elif f == "stones":  # a band of stones over a pit
            size, gap = _lerp(cfg.stone_size_range, d), _lerp(cfg.stone_gap_range, d)
            pitch = size + gap
            z[band] = base - PIT_DEPTH
            on = (np.abs(np.mod(x, pitch) - pitch / 2) <= size / 2) & (np.abs(np.mod(y, pitch) - pitch / 2) <= size / 2)
            z[band & on] = base
        elif f == "hurdle":
            z[band] = base
            z[band & (np.abs(r - (r0 + w / 2)) < 0.05)] = base + _lerp(cfg.hurdle_height_range, d)
        elif f == "rubble":
            z[band] = base + _blocky_noise(W, L, s, 0.25, _lerp(cfg.rubble_height_range, d) / 2)[band].clip(0, None)
        else:
            z[band] = base
        r0 += w
    z[r > outer] = base
    z -= base
    return z, float(z[W // 2, L // 2])


# The complex set: geometry where a foothold's outcome depends on how the foot meets it (edges at any angle, rounded
# and tilted tops, beams and slats narrower than the foot, stones of every size at changing heights), every element
# randomized on its own. Patterns are rotated, so edges are not aligned with the tile.
COMPLEX_KINDS = (
    "stones_rand",
    "stairs_rand",
    "gaps_rand",
    "beams",
    "boulders",
    "slats",
    "ridges",
    "scatter",
    "patchwork",
)
PATCH_KINDS = ("rough", "stones_rand", "beams", "boulders", "slats", "ridges", "scatter")


def _window(fx: float, fy: float, r: float, s: float, W: int, L: int):
    """Index slices of the cells within ``r`` (Chebyshev) of (fx, fy): one feature's bounding box."""
    return (
        slice(max(0, int((fx - r) / s)), min(W, int((fx + r) / s) + 2)),
        slice(max(0, int((fy - r) / s)), min(L, int((fy + r) / s) + 2)),
    )


def _rot(X, Y, th: float):
    """Coordinates (along, across) of offsets (X, Y) in a frame rotated by ``th``."""
    c, sn = np.cos(th), np.sin(th)
    return X * c + Y * sn, -X * sn + Y * c


def _wavy(x, y, cx, cy, cheb, hp, amp: float):
    """Distance out from the platform with a smooth angular wobble: rings whose edges run at changing angles."""
    a = np.arctan2(y - cy, x - cx)
    p1, p2 = np.random.uniform(0, 2 * np.pi, 2)
    return cheb - hp + amp * (0.6 * np.sin(2 * a + p1) + 0.4 * np.sin(3 * a + p2))


def _complex(k: str, d: float, cfg: LocoTerrainCfg, x, y, cheb, hp, half, s, W, L, cx, cy):
    u = np.random.uniform
    z = np.zeros((W, L))
    origin_z = 0.0
    if k == "rough":  # a patchwork region
        z = _blocky_noise(W, L, s, cfg.rough_cell, _lerp(cfg.rough_range, d))
    elif k == "stones_rand":  # stones and pegs of varied size, shape, height and tilt; some missing
        scale = (
            u(0.5, 0.8) if np.random.rand() < 0.3 * d else 1.0
        )  # a tile of pegs (>= 0.13 m: 0.35 made 9 cm pegs, under the sole)
        size, gap = _lerp(cfg.stone_size_range, d) * scale, _lerp(cfg.stone_gap_range, d) * scale
        pitch, th = size + gap, u(0, np.pi / 2)
        hj, tilt = _lerp(cfg.stone_rand_height_range, d), np.tan(np.deg2rad(_lerp(cfg.rock_tilt_range, d) + 5 * d))
        wave_a, wave_l, wave_p = u(0, _lerp(cfg.stone_wave_range, d)), u(1.5, 4.0), u(0, 2 * np.pi)
        z[:] = -PIT_DEPTH if np.random.rand() < 0.7 else -_lerp(cfg.shallow_pit_range, d)  # pit or a low floor
        n = int(np.ceil(1.5 * half / pitch)) + 1
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                if np.random.rand() < cfg.stone_missing * d:
                    continue
                gu, gv = i * pitch + u(-1, 1) * 0.15 * pitch * d, j * pitch + u(-1, 1) * 0.15 * pitch * d
                sx, sy = cx + gu * np.cos(th) - gv * np.sin(th), cy + gu * np.sin(th) + gv * np.cos(th)
                a, b = size * u(0.7, 1.3), size * u(0.7, 1.3)
                win = _window(sx, sy, 0.75 * max(a, b), s, W, L)
                du, dv = _rot(x[win[0]] - sx, y[:, win[1]] - sy, th + u(-1, 1) * 0.5 * d)
                box = (np.abs(du) <= a / 2) & (np.abs(dv) <= b / 2)
                m = (2 * du / a) ** 2 + (2 * dv / b) ** 2 <= 1 if np.random.rand() < 0.4 else box
                h0 = wave_a * np.sin(2 * np.pi * np.hypot(sx - cx, sy - cy) / wave_l + wave_p) + u(-hj, hj)
                z[win] = np.where(m, h0 + u(-tilt, tilt) * du + u(-tilt, tilt) * dv, z[win])
    elif k == "stairs_rand":  # wavy flights, every riser and tread its own, reversals, chipped and open steps
        h = _lerp(cfg.irr_step_height_range, d)
        lo, hi = _lerp(cfg.irr_tread_min_range, d), _lerp(cfg.irr_tread_max_range, d)
        outer = half - EDGE - hp
        edges, rises = [0.0], [0.0]
        while edges[-1] < outer:
            edges.append(edges[-1] + u(lo, hi))
            rises.append(
                rises[-1] + (-1 if np.random.rand() < 0.15 * d else 1) * min(h * u(0.5, 1.4), cfg.stairs_rand_cap)
            )
        edges, rises = np.array(edges[:-1]), np.array(rises[:-1])
        r = _wavy(x, y, cx, cy, cheb, hp, _lerp((0.0, 0.25), d))
        ring = np.searchsorted(edges, np.clip(r, 0.0, None), side="right") - 1
        ring = np.where(r > 0, ring + 1, 0).clip(0, len(rises) - 1)
        tread_tilt = np.tan(np.deg2rad(u(-1, 1, len(rises)) * 6 * d))
        z = rises[ring] + tread_tilt[ring] * (r - np.r_[0.0, edges][ring]) * (r > 0)
        z[cheb <= hp] = 0.0
        z[cheb >= half - EDGE] = rises[-1]
        z = z - rises[-1] if np.random.rand() < 0.5 else rises[-1] - z  # rim at 0; up or down outward
        inner = (cheb > hp + 0.1) & (cheb < half - EDGE)
        if np.random.rand() < 0.3:  # open risers: a slot in front of every step
            w = u(0.04, 0.12)
            edge_d = np.abs(r[..., None] - edges[None, None, 1:]).min(-1, initial=9.0)
            z = np.where(inner & (edge_d < w / 2), z - PIT_DEPTH, z)
        for _ in range(int(_lerp(cfg.chip_density_range, d) * (2 * half) ** 2)):  # chipped nosings, holes in treads
            fx, fy, a, b = u(0, W * s), u(0, L * s), u(0.06, 0.25), u(0.06, 0.25)
            win = _window(fx, fy, max(a, b), s, W, L)
            du, dv = _rot(x[win[0]] - fx, y[:, win[1]] - fy, u(0, np.pi))
            m = (np.abs(du) <= a / 2) & (np.abs(dv) <= b / 2) & inner[win]
            if m.any():
                z[win] = np.where(m, z[win][m].min() - (PIT_DEPTH if np.random.rand() < 0.2 else 0.0), z[win])
        origin_z = float(z[W // 2, L // 2])
    elif k == "gaps_rand":  # wavy ring gaps of varied width between ledges of varied width and height
        r = _wavy(x, y, cx, cy, cheb, hp, _lerp((0.0, 0.3), d))
        g_max, dh = _lerp(cfg.gap_width_range, d), _lerp(cfg.ledge_height_range, d)
        outer, base, r0 = half - EDGE - hp, 0.0, 0.0
        while r0 < outer:
            sw, g = u(_lerp((0.5, 0.25), d), 1.0), g_max * u(0.4, 1.0)
            z[(r > r0) & (r <= r0 + sw)] = base
            z[(r > r0 + sw) & (r <= r0 + sw + g)] = base - PIT_DEPTH
            base += u(-dh, dh)
            r0 += sw + g
        z[r > outer] = base
        z[cheb >= half - EDGE] = base
        z[cheb <= hp] = 0.0
        z -= base
        origin_z = float(z[W // 2, L // 2])
    elif k == "beams":  # a lattice of narrow beams over a pit, at varied heights and slopes
        z[:] = -PIT_DEPTH
        width, dh, slope = _lerp(cfg.beam_width_range, d), _lerp(cfg.ledge_height_range, d), np.tan(np.deg2rad(10 * d))
        th0 = u(0, np.pi)
        for th in [th0, th0 + np.pi / 2] + ([th0 + np.pi / 4] if np.random.rand() < 0.3 else []):
            along, across = _rot(x - cx, y - cy, th)
            sp = u(*_lerp2(cfg.beam_spacing_range, d))
            for vk in np.arange(-1.5 * half, 1.5 * half, sp) + u(0, sp):
                m = np.abs(across - vk) < width * u(0.8, 1.25) / 2
                z = np.where(m, np.maximum(z, u(-dh, dh) + u(-slope, slope) * along), z)
    elif k == "boulders":  # rounded and flat-topped caps on the ground or rising out of a pit
        pit = np.random.rand() < 0.5 * d + 0.1
        floor = -_lerp((0.2, 1.0), d) if pit else 0.0
        z = floor + _blocky_noise(W, L, s, cfg.rough_cell, _lerp((0.0, 0.03), d))
        r_lo, r_hi = _lerp((0.35, 0.15), d), _lerp((0.7, 0.45), d)
        n = int((_lerp((1.6, 1.0), d) if pit else u(0.4, 1.2)) * (2 * half) ** 2 / (np.pi * ((r_lo + r_hi) / 2) ** 2))
        for _ in range(n):
            fx, fy, a, b = u(0, W * s), u(0, L * s), u(r_lo, r_hi), u(r_lo, r_hi)
            top = _lerp(cfg.boulder_height_range, d) * u(0.4, 1.0) - floor
            win = _window(fx, fy, max(a, b), s, W, L)
            du, dv = _rot(x[win[0]] - fx, y[:, win[1]] - fy, u(0, np.pi))
            cap = floor + top * np.clip(1 - (du / a) ** 2 - (dv / b) ** 2, 0, None) ** u(0.25, 1.0)
            z[win] = np.maximum(z[win], cap)
    elif k == "slats":  # blocks of parallel slats (grating) at four orientations, over a pit or a low floor
        floor = -PIT_DEPTH if np.random.rand() < 0.6 else -_lerp(cfg.shallow_pit_range, d)
        B, dh = u(1.0, 2.0), _lerp((0.0, 0.1), d)
        bi, bj = (np.floor(x / B) + 0 * y).astype(int), (np.floor(y / B) + 0 * x).astype(int)
        for i in range(bi.max() + 1):
            for j in range(bj.max() + 1):
                m = (bi == i) & (bj == j)
                w = u(*cfg.slat_width_range)
                g = max(0.05, _lerp(cfg.slat_gap_range, d) * u(0.6, 1.0))
                _, across = _rot(x, y, np.pi / 4 * np.random.randint(4) + u(-0.1, 0.1))
                off = u(-dh, dh)
                z = np.where(m, np.where(np.mod(across + u(0, w + g), w + g) < w, off, floor + off), z)
    elif k == "ridges":  # sawtooth and trapezoid ridges with sharp crests, sometimes crossed
        z = _blocky_noise(W, L, s, cfg.rough_cell, _lerp((0.0, 0.02), d))
        for n_dir in range(1 if np.random.rand() < 0.7 else 2):
            lam, A = u(*_lerp2(cfg.ridge_wavelength_range, d)), _lerp(cfg.ridge_height_range, d) * u(0.6, 1.0)
            crest = u(max(0.15, A / (1.4 * lam)), 1 - max(0.15, A / (1.4 * lam)))  # slopes <= 55 deg
            flat = u(0.0, 0.4)
            along, _ = _rot(x - cx, y - cy, u(0, np.pi))
            ph = np.mod(along / lam + u(0, 1), 1.0)
            t = np.where(ph < crest, ph / crest, (1 - ph) / (1 - crest))
            z = np.maximum(z, A * np.clip(t / (1 - flat), 0, 1)) if n_dir else z + A * np.clip(t / (1 - flat), 0, 1)
    elif k == "scatter":  # rotated boxes, ramps, logs, posts and holes on rough ground
        z = _blocky_noise(W, L, s, cfg.rough_cell, _lerp((0.0, 0.02), d))
        hmax = _lerp(cfg.scatter_height_range, d)
        holes = []
        for _ in range(int(_lerp(cfg.scatter_density_range, d) * (2 * half) ** 2)):
            f = np.random.choice(("box", "ramp", "log", "post", "hole"), p=(0.35, 0.2, 0.2, 0.1, 0.15))
            fx, fy = u(0, W * s), u(0, L * s)
            a, b = (u(0.6, 2.0), u(0.1, 0.4)) if f == "log" else (u(0.15, 0.8), u(0.15, 0.8))
            win = _window(fx, fy, max(a, b), s, W, L)
            du, dv = _rot(x[win[0]] - fx, y[:, win[1]] - fy, u(0, np.pi))
            box = (np.abs(du) <= a / 2) & (np.abs(dv) <= b / 2)
            h = hmax * u(0.3, 1.0)
            if f == "box":
                top = np.where(box, h + u(-0.1, 0.1) * dv, -9.0)
            elif f == "ramp":
                top = np.where(box, h * (du / a + 0.5), -9.0)
            elif f == "log":
                top = np.where(box, np.sqrt(np.clip((b / 2) ** 2 - dv**2, 0, None)) * min(1.0, 2 * h / b), -9.0)
            elif f == "post":
                top = np.where(du**2 + dv**2 <= (a / 4) ** 2, h + 0.15 * d, -9.0)
            else:
                holes.append((win, box, -_lerp((0.1, 0.4), d)))
                continue
            z[win] = np.maximum(z[win], top)
        for win, box, depth in holes:
            z[win] = np.where(box, np.minimum(z[win], depth), z[win])
    elif k == "patchwork":  # Voronoi regions of different kinds at different levels: curbs at any angle
        seeds = np.random.uniform(0, W * s, (np.random.randint(3, 8), 2))
        region = np.argmin((x[..., None] - seeds[:, 0]) ** 2 + (y[..., None] - seeds[:, 1]) ** 2, -1)
        dh = _lerp((0.0, 0.2), d)
        for i in range(len(seeds)):
            zi, _ = _complex(
                PATCH_KINDS[np.random.randint(len(PATCH_KINDS))],
                d * u(0.6, 1.0),
                cfg,
                x,
                y,
                cheb,
                hp,
                half,
                s,
                W,
                L,
                cx,
                cy,
            )
            z = np.where(region == i, zi + u(-dh, dh), z)
    if k not in ("stairs_rand", "gaps_rand"):
        z[cheb <= hp] = 0.0
        z[cheb >= half - EDGE] = 0.0
    return z, origin_z


# The held-out kinds of the benchmark: the kinds of ETH's AME-2 G1 terrain (ame2/tasks/terrains.py AME2_TERRAINS_CFG_G1
# on 12 m tiles, custom_terrains.py) and Watch Your Step's (fpm/terrains) that the training kinds do not cover, written
# for our tiles: their (easy, hard) ranges lerped by difficulty, a feature that faces one way there a ring around the
# platform here (a circle for single features, so every heading meets it at the same distance and the benchmark's 3.5 m
# crosses it), void a pit PIT_DEPTH deep. Covered by the training kinds: AME-2's stairs, WYS's stairs, slopes, rough and
# random terrain, stepping stones, boxes and obstacles.
ETH_KINDS = (
    "ame_rough",
    "ame_boxes",
    "obstacles",
    "climb_up",
    "climb_down",
    "consecutive",
    "gaps_wide",
    "ame_pallets",
    "beam_balance",
    "ame_stones",
    "waves",
    "concentric_gaps",
    "pallets_wys",
)
# a climb, drop or jump to learn: never redrawn by the crossable filter, whose steps are walking steps
# (crossable.RISE_MAX 0.30 m, STEP_MAX 0.8 m) and its corridor +-0.6 m (between beam_balance's spokes); crossable as
# built: the way across has no holes but the one gap, and the climb is the level's
DESIGNED_KINDS = ("climb_up", "climb_down", "consecutive", "gaps_wide", "beam_balance")


def _pinned(f, x, y, cx: float, cy: float, cheb, hp: float, ro: float):
    """A smooth field ``f(X, Y)`` between the platform and the rim's inner edge ``ro``, less its linear interpolation
    along each ray from the centre between its values on those two edges: 0 at both (and on them) with its slopes kept,
    where easing it in multiplied them by up to 2."""
    X, Y = np.broadcast_arrays(x, y)
    c = np.maximum(cheb, 1e-6)
    t = np.clip((cheb - hp) / (ro - hp), 0.0, 1.0)
    edge = lambda r: f(cx + (X - cx) * r / c, cy + (Y - cy) * r / c)  # noqa: E731
    return np.where((cheb > hp) & (cheb < ro), f(X, Y) - edge(hp) * (1 - t) - edge(ro) * t, 0.0)


def _smooth_noise(W: int, L: int, s: float, cell: float, amp: float) -> np.ndarray:
    """+-amp at knots every ``cell`` m, bilinear between (_blocky_noise's knots, sloped instead of stepped)."""
    if amp <= 0:
        return np.zeros((W, L))
    n = max(2, int(round(cell / s)))
    c = np.random.uniform(-amp, amp, (W // n + 2, L // n + 2))
    i, j = np.arange(W) / n, np.arange(L) / n
    i0, j0 = i.astype(int), j.astype(int)
    fi, fj = (i - i0)[:, None], (j - j0)[None, :]
    return (
        c[i0][:, j0] * (1 - fi) * (1 - fj)
        + c[i0 + 1][:, j0] * fi * (1 - fj)
        + c[i0][:, j0 + 1] * (1 - fi) * fj
        + c[i0 + 1][:, j0 + 1] * fi * fj
    )


def _undulation(x, y, slope_deg: float, res: float):
    """AME-2's undulations as a function of (X, Y): heights uniform within a spread of tan(slope) x res at knots every
    ``res`` m, a cubic spline between them."""
    if slope_deg <= 1e-3:
        return lambda X, Y: np.zeros(np.broadcast(X, Y).shape)
    spread = np.tan(np.deg2rad(slope_deg)) * res
    kx = np.arange(-2 * res, x[-1, 0] + 2 * res, res) + np.random.uniform(0, res)
    ky = np.arange(-2 * res, y[0, -1] + 2 * res, res) + np.random.uniform(0, res)
    return RectBivariateSpline(kx, ky, np.random.uniform(-spread / 2, spread / 2, (len(kx), len(ky)))).ev


def _rect(x, y, bx: float, by: float, a: float, b: float):
    """Cells of the axis-aligned box [bx, bx + a) x [by, by + b)."""
    return (x >= bx) & (x < bx + a) & (y >= by) & (y < by + b)


def _ledge_boxes(z, d: float, R: float, top: float, rough, x, y, cx, cy, s, W, L):
    """AME-2's climbing front: boxes centred on the circle of radius ``R`` (the ledge), 20 % longer than their 2.4-3.2 m
    spacing along it and 0.8-1.6 m deep, tops +-5 cm about ``top``; at difficulty d yawed +-45 deg x d, tilted +-5
    (along) and +-7.5 deg (across) x d, plus ``rough``. z is raised to their tops."""
    u = np.random.uniform
    n = max(3, int(round(2 * np.pi * R / u(2.4, 3.2))))
    bl, th0 = 1.2 * 2 * np.pi * R / n, u(0, 2 * np.pi)
    for i in range(n):
        th = th0 + 2 * np.pi * i / n + u(-0.2, 0.2) / R
        bx, by, bw = cx + R * np.cos(th), cy + R * np.sin(th), u(0.8, 1.6)
        win = _window(bx, by, 0.5 * np.hypot(bl, bw), s, W, L)
        du, dv = _rot(x[win[0]] - bx, y[:, win[1]] - by, th + np.pi / 2 + u(-np.pi / 4, np.pi / 4) * d)
        h = top + u(-0.05, 0.05) + np.tan(u(-0.087, 0.087) * d) * du + np.tan(u(-0.13, 0.13) * d) * dv + rough[win]
        z[win] = np.where((np.abs(du) <= bl / 2) & (np.abs(dv) <= bw / 2), np.maximum(z[win], h), z[win])


def _jags(z, R: float, h: float, x, y, cx, cy, s, W, L):
    """AME-2's consecutive-climb edge: 0.5 m squares turned 45 deg every 0.9-1.4 m along the circle of radius ``R`` (30
    % left out), +-0.35 m along it and +-0.1 m across, tops h +-5 cm; z is raised to them."""
    u = np.random.uniform
    n = max(4, int(round(2 * np.pi * R / u(0.87, 1.37))))
    th0 = u(0, 2 * np.pi)
    for i in range(n):
        if np.random.rand() < 0.3:
            continue
        th, rr = th0 + 2 * np.pi * i / n + u(-0.35, 0.35) / R, R + u(-0.1, 0.1)
        bx, by = cx + rr * np.cos(th), cy + rr * np.sin(th)
        win = _window(bx, by, 0.36, s, W, L)
        du, dv = _rot(x[win[0]] - bx, y[:, win[1]] - by, th)
        z[win] = np.where(np.abs(du) + np.abs(dv) <= 0.25 * np.sqrt(2), np.maximum(z[win], h + u(-0.05, 0.05)), z[win])


def _eth(k: str, d: float, cfg: LocoTerrainCfg, x, y, cheb, hp, half, s, W, L, cx, cy):
    """One ETH_KINDS tile: heights, platform height and pit-rim map: on the pit floors (cells over a void) the level of
    the ground the pit was cut from, -inf on ground (a ledge, wall or post beside a pit is ground); for LocoMDP's falls.
    """
    u = np.random.uniform
    z, pit, depth = np.zeros((W, L)), np.zeros((W, L), dtype=bool), PIT_DEPTH
    rad = np.hypot(x - cx, y - cy)
    origin_z = 0.0
    if k == "ame_rough":  # undulations up to 20 deg (knots 3 m apart) under 10 cm blocks of up to 16 cm spread
        z = _pinned(
            _undulation(x, y, _lerp(cfg.ame_slope_deg_range, d), cfg.undulation_res),
            x,
            y,
            cx,
            cy,
            cheb,
            hp,
            half - EDGE,
        )
        z += _blocky_noise(W, L, s, 0.1, _lerp(cfg.ame_rough_range, d) / 2)
    elif (
        k == "ame_boxes"
    ):  # 0.8-2 m boxes raised or sunk by up to 5-30 cm, overlaps adding up (20 on AME-2's 144 m^2 tile)
        hmax = _lerp(cfg.ame_box_height_range, d)
        for _ in range(int(round(cfg.ame_box_density * (2 * half) ** 2))):
            a, b = u(*cfg.ame_box_size_range, 2)
            z[_rect(x, y, u(0, W * s - a), u(0, L * s - b), a, b)] += u(-hmax, hmax)
    elif (
        k == "obstacles"
    ):  # posts 0.2-2 m tall and as deep holes, 0.3-0.8 m wide, up to 0.5 per m^2, on undulations up to 20 deg
        z = _pinned(
            _undulation(x, y, _lerp(cfg.ame_slope_deg_range, d), cfg.undulation_res),
            x,
            y,
            cx,
            cy,
            cheb,
            hp,
            half - EDGE,
        )
        obs = np.zeros((W, L))
        for _ in range(int(_lerp(cfg.obstacle_density_range, d) * (2 * half) ** 2)):
            a, b = u(*cfg.obstacle_size_range, 2)
            bx, by = u(0, W * s - a), u(0, L * s - b)
            if bx < cx + hp and bx + a > cx - hp and by < cy + hp and by + b > cy - hp:  # off the platform, as AME-2's
                continue
            obs[_rect(x, y, bx, by, a, b)] += u(*cfg.obstacle_height_range) * (-1 if np.random.rand() > 0.5 else 1)
        obs = obs.clip(-cfg.obstacle_height_range[1], cfg.obstacle_height_range[1])  # overlaps add up (AME-2's), to 2 m
        z, pit, depth = z + obs, obs < 0, -obs
    elif k in (
        "climb_up",
        "climb_down",
    ):  # a ledge 0.1-0.65 m up at 2.5 m / 0.2-0.88 m down at 1.6 m, its edge rough boxes
        up = k == "climb_up"
        h, R = _lerp(cfg.climb_up_range if up else cfg.climb_down_range, d), cfg.climb_up_r if up else cfg.climb_down_r
        rough = _smooth_noise(W, L, s, 0.25, 0.05 * d)
        z = np.where(rad < R, -h if up else h, 0.0)
        _ledge_boxes(z, d, R, 0.0 if up else h, rough, x, y, cx, cy, s, W, L)
        origin_z = -h if up else h
    elif k == "consecutive":  # two steps up and two down, each 0.05-0.35 m, the edges jagged by turned squares
        h = _lerp(cfg.consecutive_range, d)
        for R, lv in zip(cfg.consecutive_r, (h, 2 * h, h, 0.0)):  # the level outside each edge
            z = np.where(rad >= R, lv, z)
        for R, top in zip(cfg.consecutive_r, (h, 2 * h, 2 * h, h)):  # the upper side's
            _jags(z, R, top, x, y, cx, cy, s, W, L)
    elif k == "gaps_wide":  # one gap 0.18-0.8 m wide at 1.6 m, the far side up or down by up to a quarter of its width
        g = _lerp(cfg.gap_wide_range, d)
        dh, R = u(-0.25 * g, 0.25 * g), cfg.gap_wide_r
        pit = (rad >= R) & (rad < R + g)
        z = np.where(rad < R, -dh, np.where(pit, min(-dh, 0.0) - PIT_DEPTH, 0.0))
        origin_z = -dh
    elif (
        k == "ame_pallets"
    ):  # parallel slats over a pit at one orientation, 0.4-0.16 m wide with 0.16-0.24 m gaps, +-0-0.1 m
        w, g, sh = _lerp(cfg.pallet_width_range, d), _lerp(cfg.pallet_gap_range, d), _lerp(cfg.pallet_step_range, d)
        along, _ = _rot(x - cx, y - cy, u(-np.pi / 2, np.pi / 2))
        idx = np.rint(along / (w + g)).astype(int)
        n = int(np.abs(idx).max())
        off = sh * u(-0.5, 0.5, 2 * n + 1)
        off[n] = 0.0  # the slat through the spawn
        on = np.abs(along - idx * (w + g)) <= w / 2
        z, pit = np.where(on, off[idx + n], -PIT_DEPTH), ~on
    elif k == "beam_balance":  # a 0.5-0.17 m beam over a 2 m gap: here 12 spokes across a ring pit at 1.45-3.35 m
        w, R0 = _lerp(cfg.beam_balance_width_range, d), 1.45
        R1, dh, a = R0 + cfg.beam_balance_gap, u(-0.05 * d, 0.05 * d), 0.087 * d
        ring = (rad >= R0) & (rad < R1)
        z = np.where(rad < R0, -dh, np.where(ring, min(-dh, 0.0) - PIT_DEPTH, 0.0))
        pit = ring.copy()
        th0 = u(0, 2 * np.pi)
        for i in range(cfg.beam_balance_count):  # yaw, pitch and roll up to 5 deg x d about the middle, as AME-2's
            th = th0 + 2 * np.pi * i / cfg.beam_balance_count
            bx, by = cx + 0.5 * (R0 + R1) * np.cos(th), cy + 0.5 * (R0 + R1) * np.sin(th)
            du, dv = _rot(x - bx, y - by, th + u(-a, a))
            m = (
                ring & (np.abs(dv) <= w / 2) & (np.abs(du) <= 0.5 * (R1 - R0) + 0.2)
            )  # not its line's far side of the ring
            z = np.where(m, -dh + np.tan(u(-a, a)) * du + np.tan(u(-a, a)) * dv, z)
            pit &= ~m
        origin_z = -dh
    elif k == "ame_stones":  # a grid of 0.71-0.41 m cells (rows staggered), each stone 2 x 0.08-0.12 m smaller with its
        # top shifted up to 0.11 m and +-1-6 cm high; 6 % missing, 4 % raised 1.5 m into posts; platform and rim
        # -0.05..+0.15 m over them
        P, g, hb = (
            _lerp(cfg.ame_stone_size_range, d),
            _lerp(cfg.ame_stone_gap_range, d),
            _lerp(cfg.ame_stone_height_range, d),
        )
        base = -u(-0.05, 0.15)
        z[:], pit[:] = base - PIT_DEPTH, True
        ox, oy = u(0, P, 2)
        n = int(np.ceil(half / P)) + 1
        for i in range(-n, n + 1):
            sy = u(-0.5, 0.5) * P
            for j in range(-n, n + 1):
                x0, y0 = cx + ox + i * P - P / 2, cy + oy + sy + j * P - P / 2  # the cell's corner
                nx, ny = u(-g / 1.1, g / 1.1, 2)
                h, r = base + u(-hb, hb), np.random.rand()
                if r < 0.06:  # sunk
                    continue
                if r < 0.10 and max(abs(x0 + P / 2 - cx), abs(y0 + P / 2 - cy)) >= hp + P / 2:
                    h += 1.5
                win = _window(x0 + P / 2 + nx, y0 + P / 2 + ny, P / 2, s, W, L)
                m = _rect(x[win[0]], y[:, win[1]], x0 + g + nx, y0 + g + ny, P - 2 * g, P - 2 * g)
                z[win], pit[win] = np.where(m, h, z[win]), pit[win] & ~m
    elif (
        k == "waves"
    ):  # Watch Your Step's waves: Isaac Lab's wave terrain on their 30 m tiles (4 waves, 7.5 m), 0.05-0.25 m
        A, kk, p1, p2 = _lerp(cfg.wave_amp_range, d), 2 * np.pi / cfg.wave_length, u(0, 2 * np.pi), u(0, 2 * np.pi)
        z = _pinned(
            lambda X, Y: A / 2 * (np.sin(kk * X + p1) + np.cos(kk * Y + p2)), x, y, cx, cy, cheb, hp, half - EDGE
        )
    elif (
        k == "concentric_gaps"
    ):  # Watch Your Step's: square rings 0.6-0.3 m wide, +-5 cm, between 0.2-0.35 m gaps over a pit
        g, gw = _lerp(cfg.cgap_width_range, d), _lerp(cfg.cgap_ground_range, d)
        r = cheb - hp + u(0, g + gw)
        idx = np.floor(r / (g + gw)).astype(int)
        on = np.mod(r, g + gw) < gw
        z, pit = np.where(on, u(-0.05, 0.05, int(idx.max()) + 1)[idx], -PIT_DEPTH), ~on
    elif (
        k == "pallets_wys"
    ):  # Watch Your Step's pallets: rows of 0.25-0.5 m cells 5 cm apart (0.25 m at the top level), each a
        # pallet shrunk to 85-100 %, turned up to what fits (<= 20 deg), +-5 cm, over a pit, until 80 % of the area is
        # covered
        hi, gap = _lerp(cfg.wpallet_size_range, d), 0.05
        lo = min(0.25, hi)
        z[:], pit[:] = -PIT_DEPTH, True
        cells, py = [], 0.0
        while py + (cl := u(lo, hi)) <= L * s:
            px = 0.0
            while px + (cw := u(lo, hi)) <= W * s:
                cells.append((px, py, cw, cl))
                px += cw + gap
            py += cl + gap
        cells = [
            (px, py, cw, cl)
            for px, py, cw, cl in cells
            if abs(px + cw / 2 - cx) >= hp + cw / 2 + gap or abs(py + cl / 2 - cy) >= hp + cl / 2 + gap
        ]
        covered, target = 0.0, 0.8 * ((2 * half) ** 2 - (2 * hp) ** 2)
        for i in np.random.permutation(len(cells)):
            if covered >= target:
                break
            px, py, cw, cl = cells[i]
            f = u(0.85, 1.0)
            w, ln, th = cw * f, cl * f, 0.0
            for cand in np.deg2rad(np.arange(20.0, 0.0, -2.0)):
                ct, st = abs(np.cos(cand)), abs(np.sin(cand))
                if w * ct + ln * st <= cw and w * st + ln * ct <= cl:
                    th = u(-cand, cand)
                    break
            ex, ey = w * abs(np.cos(th)) + ln * abs(np.sin(th)), w * abs(np.sin(th)) + ln * abs(np.cos(th))
            bx, by = px + ex / 2 + u(0, max(cw - ex, 0.0)), py + ey / 2 + u(0, max(cl - ey, 0.0))
            win = _window(bx, by, 0.5 * max(ex, ey), s, W, L)
            du, dv = _rot(x[win[0]] - bx, y[:, win[1]] - by, th)
            m = (np.abs(du) <= w / 2) & (np.abs(dv) <= ln / 2)
            z[win], pit[win] = np.where(m, u(-0.05, 0.05), z[win]), pit[win] & ~m
            covered += w * ln
    z[cheb <= hp] = origin_z
    z[cheb >= half - EDGE] = 0.0
    pit[(cheb <= hp) | (cheb >= half - EDGE)] = False
    return z, origin_z, np.where(pit, z + depth, -np.inf)


# Isaac Lab's mesher (slope_threshold) moves the lower cell of a step steeper than this one cell toward the higher one:
# an isolated step becomes a vertical wall; a ramp steeper than this stays a ramp, one cell over
WALL_SLOPE = 0.75

PIT_TILES: dict[
    tuple[int, int], tuple[float, float, float, np.ndarray]
] = {}  # (row, col): x, y of cell (0, 0), cell, rims


# LocoTerrainCfg.tile_mix: the share of tiles made at 10 cm instead of the generator's horizontal_scale (the training
# terrain makes all of them at 10 cm, which Newton rasterizes at 2.5 cm)
TILE_MIX_SCALE = 0.1


# Terrain cache (set_terrain_cache; scripts/evaluate.py --terrain_cache): a generated terrain is stored once per key and
# loaded instead of generated (the 47-column benchmark: ~100 s of tiles and crossability redraws, a 96 M-face mesh into
# USD and its rasterization). Stored: Newton's rasterized grid and its bounds (create_from_mesh builds the Heightfield
# and its placement from them as from a fresh rasterization), the tile origins, PIT_TILES, the crossability redraws
# (TILE_LOG) and numpy's global state after the tiles. The key: the generator config, MAX_HFIELD_CELLS, the source of
# the code that turns it into the grid (this module, crossable, label_model, Isaac Lab's generator / meshing / importer,
# Newton's rasterizer and heightfield injection), the library versions and the label model's bytes. A stored terrain
# equals the generated one bit for bit.
CACHE_DIR = ""


def set_terrain_cache(path: str):
    """Store generated terrains under ``path`` and load them from there ("": generate every time, the default)."""
    global CACHE_DIR
    CACHE_DIR = path


def _sha(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def terrain_cache_key(cfg: TerrainGeneratorCfg) -> str:
    import isaaclab.terrains.height_field.utils as hf_utils
    import isaaclab.terrains.terrain_generator as tg
    import isaaclab.terrains.terrain_importer as ti
    import isaaclab_newton.physics.newton_manager as nm
    import newton._src.utils.heightfield as nhf
    import trimesh
    import warp
    from isaaclab.utils.dict import class_to_dict

    import sole.affordance.label_model as label_model
    import sole.terrain.crossable as crossable

    src = {
        os.path.basename(f): _sha(open(f, "rb").read())
        for f in (__file__, *(m.__file__ for m in (crossable, label_model, tg, hf_utils, ti, nm, nhf)))
    }
    priors = {
        p: _sha(open(p, "rb").read())
        for p in {getattr(c, "crossable_prior", "") for c in cfg.sub_terrains.values()}
        if p
    }
    desc = {
        "cfg": class_to_dict(cfg),
        "max_cells": MAX_HFIELD_CELLS,
        "src": src,
        "priors": priors,
        "versions": [newton.__version__, warp.__version__, trimesh.__version__, np.__version__],
    }
    return _sha(json.dumps(desc, sort_keys=True, default=str).encode())[:20]


def _save_terrain_cache(entry: dict, heights: np.ndarray, bounds, resolution: float, max_cells: int):
    pits = sorted(entry["pits"].items())
    out = {
        "heights": heights,
        "bounds": np.array(bounds, dtype=np.float64),
        "resolution": np.float64(resolution),
        "max_cells": np.int64(max_cells),
        "origins": entry["origins"],
        "tile_log": np.array(json.dumps(entry["tile_log"])),
        "pit_rc": np.array([rc for rc, _ in pits], dtype=np.int64).reshape(-1, 2),
        "pit_xys": np.array([v[:3] for _, v in pits], dtype=np.float64).reshape(-1, 3),
        "np_keys": entry["np_state"][1],
        "np_rest": np.array(entry["np_state"][2:], dtype=np.float64),
    }
    out |= {f"pit_{i}": v[3] for i, (_, v) in enumerate(pits)}
    os.makedirs(os.path.dirname(entry["path"]) or ".", exist_ok=True)
    tmp = entry["path"] + f".tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, entry["path"])
    print(f"terrain cache: stored {entry['path']} ({os.path.getsize(entry['path']) / 1e6:.0f} MB)", flush=True)


def _load_terrain_cache(path: str) -> dict:
    z = np.load(path)
    pits = {
        (int(r), int(c)): (float(x), float(y), float(s), z[f"pit_{i}"])
        for i, ((r, c), (x, y, s)) in enumerate(zip(z["pit_rc"], z["pit_xys"]))
    }
    rest = z["np_rest"]
    return {
        "path": path,
        "heights": z["heights"],
        "bounds": z["bounds"],
        "resolution": float(z["resolution"]),
        "max_cells": int(z["max_cells"]),
        "origins": z["origins"],
        "pits": pits,
        "tile_log": [tuple(e) for e in json.loads(str(z["tile_log"]))],
        "np_state": ("MT19937", z["np_keys"], int(rest[0]), int(rest[1]), float(rest[2])),
    }


class LocoTerrainGenerator(TerrainGenerator):
    """Isaac Lab's terrain generator, also keeping each ETH_KINDS tile's pit-rim map with its world placement
    (PIT_TILES) for pit_floor_map. The tiles are generated and placed one at a time (_get_terrain_mesh, then
    _add_sub_terrain). With set_terrain_cache, a terrain generated before is loaded instead (its mesh a flat stand-in
    over the same extent: the simulator's heightfield comes from the stored grid)."""

    def __init__(self, cfg: TerrainGeneratorCfg, device: str = "cpu"):
        PIT_TILES.clear()
        self._mix_rng = np.random.default_rng(
            [cfg.seed or 0, 7]
        )  # its own stream: the tiles' draws stay as without the mix
        self._tile_scale = None
        self._entry = None
        _HF_PENDING.pop("entry", None)
        if CACHE_DIR:
            assert cfg.curriculum and cfg.seed is not None, "the terrain cache needs a seeded curriculum terrain"
            path = os.path.join(CACHE_DIR, f"terrain_{terrain_cache_key(cfg)}.npz")
            self._entry = _load_terrain_cache(path) if os.path.exists(path) else {"path": path}
            print(
                f"terrain cache: {'loading' if 'heights' in self._entry else 'generating, then storing'} {path}",
                flush=True,
            )
        super().__init__(cfg, device)
        if self._entry is not None:
            assert not self.flat_patches, "the terrain cache does not store flat patches"
            _HF_PENDING["entry"] = (
                self._entry
            )  # the next mesh rasterization (the simulator's heightfield) reads or stores it

    def _generate_curriculum_terrains(self):
        e = self._entry
        if e is None or "heights" not in e:
            n0 = len(TILE_LOG)
            super()._generate_curriculum_terrains()
            if e is not None:  # what the tiles left besides their meshes, as they left it
                e.update(
                    origins=self.terrain_origins.copy(),
                    pits=dict(PIT_TILES),
                    tile_log=TILE_LOG[n0:],
                    np_state=np.random.get_state(),
                )
            return
        self.terrain_origins[:] = e["origins"]
        PIT_TILES.update(e["pits"])
        TILE_LOG.extend(e["tile_log"])
        np.random.set_state(e["np_state"])

    def _add_terrain_border(self):
        if self._entry is None or "heights" not in self._entry:
            return super()._add_terrain_border()
        import trimesh

        c, b = self.cfg, self.cfg.border_width  # a flat quad over the tiles and their border (the stored grid's extent)
        x1, y1 = c.num_rows * c.size[0] + b, c.num_cols * c.size[1] + b
        v = np.array([[-b, -b, 0.0], [x1, -b, 0.0], [x1, y1, 0.0], [-b, y1, 0.0]])
        self.terrain_meshes.append(trimesh.Trimesh(vertices=v, faces=np.array([[0, 1, 2], [0, 2, 3]]), process=False))

    def _get_terrain_mesh(self, difficulty: float, cfg):
        _PIT["kept"] = None  # tiles not made by loco_heights leave none
        mix = getattr(cfg, "tile_mix", 0.0)
        if mix and self._mix_rng.random() < mix:
            cfg = copy.copy(cfg)
            cfg.horizontal_scale = TILE_MIX_SCALE
        self._tile_scale = cfg.horizontal_scale
        return super()._get_terrain_mesh(difficulty, cfg)

    def _add_sub_terrain(self, mesh, origin, row: int, col: int, sub_terrain_cfg):
        m, _PIT["kept"] = _PIT["kept"], None
        if m is not None:  # height_field_to_mesh pads the tile by a border of at least one cell; the terrain is centred
            s = self._tile_scale  # the scale this tile was made at (--tile_mix)
            b = (to_discrete_units(sub_terrain_cfg.border_width, s) + 1) * s
            PIT_TILES[(row, col)] = (
                (row - 0.5 * self.cfg.num_rows) * self.cfg.size[0] + b,
                (col - 0.5 * self.cfg.num_cols) * self.cfg.size[1] + b,
                s,
                m,
            )
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)


def pit_floor_map(hm: HeightMap, tiles=None) -> HeightMap:
    """For LocoMDP's falls with LocoRewardCfg.term_pit_mask, on ``hm``'s grid (float16, read with HeightMap.nearest): on
    the held-out (ETH_KINDS) tiles (``tiles``: (x, y of cell (0, 0), cell, pit-rim map (x, y)) per tile, default
    PIT_TILES of the terrain generated last; the sim2sim runners pass their one tile) the level of the ground each pit
    floor was cut from and -inf on ground (their ledges, walls and posts are ground); NaN elsewhere (other kinds,
    foreign tiles, the border): the falls stay as they were there, where nothing stands tall beside lower ground but a
    pit's rim. A tile's pits also take the cells within one of its cells that lie 15 cm or more below their rim (every
    pit is 0.2 m deep or more): meshing moves a wall by up to a cell (slope_threshold), and the tiles come at the
    sub-terrain's horizontal_scale, coarser than ``hm``."""
    pit = torch.full_like(hm.h, float("nan"), dtype=torch.float16)
    xs = hm.x0 + hm.dx * torch.arange(hm.ncol, device=hm.h.device)
    ys = hm.y0 + hm.dy * torch.arange(hm.nrow, device=hm.h.device)
    for x0, y0, s, m in PIT_TILES.values() if tiles is None else tiles:
        c = ((xs >= x0 - s / 2) & (xs < x0 + (m.shape[0] - 0.5) * s)).nonzero()[:, 0]
        r = ((ys >= y0 - s / 2) & (ys < y0 + (m.shape[1] - 0.5) * s)).nonzero()[:, 0]
        if len(c) and len(r):
            i, j = ((xs[c] - x0) / s).round().long(), ((ys[r] - y0) / s).round().long()
            near, grown = (
                torch.tensor(a, device=pit.device)[i][:, j].T for a in (m, maximum_filter(m, size=3, mode="nearest"))
            )
            low = torch.isfinite(grown) & (hm.h[r[0] : r[-1] + 1, c[0] : c[-1] + 1] < grown - 0.15)
            pit[r[0] : r[-1] + 1, c[0] : c[-1] + 1] = torch.where(
                torch.isfinite(near), near, torch.where(low, grown, -torch.inf)
            ).half()
    return HeightMap(pit, hm.x0, hm.y0, hm.dx, hm.dy)


def kind_tile_map(hm: HeightMap, origins: torch.Tensor, col_kind, kind_names: list, kinds: list) -> HeightMap:
    """1 on ``hm``'s cells inside the tiles of the terrain ``kinds`` (names), 0 elsewhere (float16, read with
    HeightMap.nearest): the tiles of column c are ``kind_names[col_kind[c]]``, each a TILE square around its origin
    (``origins`` (rows, cols, 3), the TerrainImporter's terrain_origins). For LocoMDP.unsafe_skip and lead_tiles."""
    unknown = [k for k in kinds if k not in kind_names]
    if unknown:
        raise ValueError(f"terrain kinds {unknown} not among this terrain's kinds {kind_names}")
    want = {kind_names.index(k) for k in kinds}
    m = torch.zeros_like(hm.h, dtype=torch.float16)
    xs = hm.x0 + hm.dx * torch.arange(hm.ncol, device=hm.h.device)
    ys = hm.y0 + hm.dy * torch.arange(hm.nrow, device=hm.h.device)
    org = torch.as_tensor(origins, device=hm.h.device, dtype=torch.float32)
    for c in range(org.shape[1]):
        if int(col_kind[c]) not in want:
            continue
        for r in range(org.shape[0]):
            ox, oy = float(org[r, c, 0]), float(org[r, c, 1])
            ci = ((xs >= ox - TILE / 2) & (xs < ox + TILE / 2)).nonzero()[:, 0]
            ri = ((ys >= oy - TILE / 2) & (ys < oy + TILE / 2)).nonzero()[:, 0]
            if len(ci) and len(ri):
                m[ri[0] : ri[-1] + 1, ci[0] : ci[-1] + 1] = 1
    return HeightMap(m, hm.x0, hm.y0, hm.dx, hm.dy)


@configclass
class LocoTerrainCfg(HfTerrainBaseCfg):
    function = loco_terrain
    kind: str = MISSING
    tile_mix: float = 0.0  # chance a tile is made at TILE_MIX_SCALE instead of horizontal_scale (--tile_mix)
    platform_width: float = PLATFORM
    rough_range: tuple[float, float] = (0.01, 0.05)
    rough_cell: float = 0.1
    step_height_range: tuple[float, float] = (0.04, 0.20)
    step_width_range: tuple[float, float] = (0.28, 0.40)
    gap_width_range: tuple[float, float] = (0.08, 0.55)
    gap_solid_range: tuple[float, float] = (0.5, 1.0)
    stone_size_range: tuple[float, float] = (0.60, 0.25)
    stone_gap_range: tuple[float, float] = (0.04, 0.35)
    stone_jitter: float = 0.05
    stone_height_jitter: float = 0.04
    slope_deg_range: tuple[float, float] = (5.0, 25.0)
    slope_rough: float = 0.02
    hurdle_height_range: tuple[float, float] = (0.05, 0.30)
    hurdle_thick_range: tuple[float, float] = (0.08, 0.15)
    hurdle_spacing_range: tuple[float, float] = (0.8, 1.4)
    rubble_height_range: tuple[float, float] = (0.04, 0.22)
    rubble_size_range: tuple[float, float] = (0.15, 0.6)
    rubble_density: float = 2.0  # boxes per m^2
    rock_size_range: tuple[float, float] = (0.55, 0.30)
    rock_gap_range: tuple[float, float] = (0.05, 0.25)
    rock_height_range: tuple[float, float] = (0.02, 0.15)
    rock_tilt_range: tuple[float, float] = (0.0, 15.0)
    irr_step_height_range: tuple[float, float] = (0.06, 0.22)
    irr_tread_min_range: tuple[float, float] = (0.32, 0.20)
    irr_tread_max_range: tuple[float, float] = (0.40, 0.28)
    stairs_rand_cap: float = 0.28  # tallest riser of stairs_rand
    mixed_band_range: tuple[float, float] = (0.5, 1.0)
    mixed_curb_range: tuple[float, float] = (0.05, 0.22)
    # complex set
    stone_rand_height_range: tuple[float, float] = (0.02, 0.12)  # per-stone spread
    stone_wave_range: tuple[float, float] = (0.0, 0.15)  # stones rising and falling along the way
    stone_missing: float = 0.12
    shallow_pit_range: tuple[float, float] = (0.08, 0.35)
    chip_density_range: tuple[float, float] = (0.1, 1.5)  # per m^2
    ledge_height_range: tuple[float, float] = (0.0, 0.15)
    beam_width_range: tuple[float, float] = (
        0.45,
        0.15,
    )  # 0.12 leaves a 7 cm sole +-2 cm: uncrossable (sole.terrain.crossable)
    beam_spacing_range: tuple[tuple[float, float], tuple[float, float]] = ((0.6, 0.9), (0.8, 1.4))
    boulder_height_range: tuple[float, float] = (0.08, 0.35)
    # slats of 10-20 cm, none narrower than the 7 cm sole: run along the walking direction, narrower slats are rails
    # over a 1 m pit that the crossability check cannot catch (its 4 cm patch does not resolve slat gaps: precision 0
    # for slats)
    slat_width_range: tuple[float, float] = (0.10, 0.20)
    slat_gap_range: tuple[float, float] = (0.05, 0.2)
    ridge_wavelength_range: tuple[tuple[float, float], tuple[float, float]] = ((0.8, 1.4), (0.4, 0.8))
    ridge_height_range: tuple[float, float] = (0.03, 0.2)
    scatter_height_range: tuple[float, float] = (0.06, 0.3)
    scatter_density_range: tuple[float, float] = (0.3, 1.0)  # per m^2
    # ETH_KINDS: AME-2's G1 values (custom_terrains.py) and Watch Your Step's (fpm/terrains/__init__.py)
    ame_slope_deg_range: tuple[float, float] = (0.0, 20.0)  # undulations (ame_rough, obstacles)
    ame_rough_range: tuple[float, float] = (0.0, 0.16)  # spread of the 10 cm blocks
    undulation_res: float = 3.0  # [m] between the undulations' knots
    ame_box_size_range: tuple[float, float] = (0.8, 2.0)  # each side, per box
    ame_box_height_range: tuple[float, float] = (0.05, 0.3)  # up or down
    ame_box_density: float = 20 / 144  # per m^2 (20 on a 12 m tile)
    obstacle_density_range: tuple[float, float] = (0.0, 0.5)  # per m^2
    obstacle_height_range: tuple[float, float] = (0.2, 2.0)  # tall, or as deep (half of them), per obstacle
    obstacle_size_range: tuple[float, float] = (0.3, 0.8)
    climb_up_range: tuple[float, float] = (0.1, 0.65)
    climb_down_range: tuple[float, float] = (0.2, 0.88)
    climb_up_r: float = 2.5  # [m] the ledge's radius (AME-2: 2.5 m ahead of the spawn)
    climb_down_r: float = 1.6  # (AME-2: 1.0 m ahead; ours clears the 2 m platform's corners)
    consecutive_range: tuple[float, float] = (0.05, 0.35)  # each of the two steps up (and down)
    consecutive_r: tuple[float, float, float, float] = (
        1.5,
        2.3,
        2.8,
        3.4,
    )  # the edges (AME-2: 0.8, 1.7, 2.2, 3.1 m ahead)
    gap_wide_range: tuple[float, float] = (0.18, 0.8)  # AME-2: to 1.2 m; the G1's walking reach is ~0.8 m
    gap_wide_r: float = 1.6  # [m] the gap's near edge (AME-2: 1.0 m ahead)
    pallet_width_range: tuple[float, float] = (0.4, 0.16)
    pallet_gap_range: tuple[float, float] = (0.16, 0.24)
    pallet_step_range: tuple[float, float] = (0.0, 0.2)  # spread of the slats' heights
    beam_balance_width_range: tuple[float, float] = (0.5, 0.17)
    beam_balance_gap: float = 1.9  # [m] (AME-2: 2.0)
    beam_balance_count: int = 12  # spokes: any heading is within 15 deg of one
    ame_stone_size_range: tuple[float, float] = (0.71, 0.41)  # the grid's cell
    ame_stone_gap_range: tuple[float, float] = (0.08, 0.12)  # the stone is this much smaller on every side
    ame_stone_height_range: tuple[float, float] = (0.01, 0.06)
    wave_amp_range: tuple[float, float] = (0.05, 0.25)
    wave_length: float = 7.5  # [m] (WYS: 4 waves on a 30 m tile)
    cgap_width_range: tuple[float, float] = (0.2, 0.35)
    cgap_ground_range: tuple[float, float] = (0.6, 0.3)
    wpallet_size_range: tuple[float, float] = (0.5, 0.25)  # the cells' largest side (smallest: 0.25)
    # label model (scripts/train_label_model.py) for sole.terrain.crossable: redraw tiles that cannot be crossed
    crossable_prior: str = ""
    crossable_tries: int = 24
    crossable_min: float = 0.75  # share of the walking directions


TERRAIN_PROPORTIONS = {"flat": 1.0, "rough": 1.0, "stairs_up": 2.5, "stairs_down": 2.5, "gaps": 2.5, "stones": 2.5}
# with SGS the proportions only set how many tiles (variety) a kind has: draws are per (kind, level) cell
REALISTIC_PROPORTIONS = {
    "slopes": 2.0,
    "hurdles": 2.0,
    "rubble": 2.0,
    "rocks": 2.0,
    "stairs_irregular": 2.0,
    "mixed": 4.0,
}
COMPLEX_PROPORTIONS = {k: 2.0 for k in COMPLEX_KINDS} | {"patchwork": 3.0}
TERRAIN_SETS = {"base": TERRAIN_PROPORTIONS, "realistic": {**TERRAIN_PROPORTIONS, **REALISTIC_PROPORTIONS}}
# every older kind keeps one column (mixed two) beside the new ones: 32 columns
TERRAIN_SETS["complex"] = {k: 1.0 for k in TERRAIN_SETS["realistic"]} | {"mixed": 2.0} | COMPLEX_PROPORTIONS
TERRAIN_SETS["complex_only"] = COMPLEX_PROPORTIONS  # 19 columns: the foot drops on the complex kinds
# the benchmark: the complex set and the held-out kinds, two columns for AME-2's two big shares (climb_up 0.2, stones
# 0.3): 47 columns
ETH_PROPORTIONS = {k: 1.0 for k in ETH_KINDS} | {"climb_up": 2.0, "ame_stones": 2.0}
TERRAIN_SETS["all"] = TERRAIN_SETS["complex"] | ETH_PROPORTIONS
ALL_PROPORTIONS = TERRAIN_SETS["realistic"] | COMPLEX_PROPORTIONS | ETH_PROPORTIONS


def terrain_generator_cfg(
    num_rows: int = 10,
    num_cols: int = 12,
    horizontal_scale: float = 0.025,
    seed: int = 0,
    proportions: dict[str, float] | None = None,
    crossable_prior: str = "",
    stairs_max: float = 0.0,
    tile_mix: float = 0.0,
) -> TerrainGeneratorCfg:
    """``crossable_prior``: redraw tiles that cannot be crossed (LocoTerrainCfg.crossable_prior). ``stairs_max``: the
    tallest riser of stairs_up / stairs_down at the top level (0: 0.20 m); the irregular and random flights follow, up
    to what a step can rise (sole.terrain.crossable.RISE_MAX: 0.30 m with their 1.3x and 1.4x riser spread).
    ``tile_mix``: LocoTerrainCfg.tile_mix."""
    props = proportions or TERRAIN_PROPORTIONS
    # the tiles at the generator's scale: Isaac Lab's generator does not override a sub-terrain's horizontal_scale, so
    # without it they would take HfTerrainBaseCfg's 0.1 m
    tk = {"crossable_prior": crossable_prior, "horizontal_scale": horizontal_scale, "vertical_scale": 0.005}
    if tile_mix:
        tk["tile_mix"] = tile_mix
    if stairs_max:
        tk |= {
            "step_height_range": (0.04, stairs_max),
            "irr_step_height_range": (0.06, min(stairs_max, 0.23)),
            "stairs_rand_cap": 0.30,
        }
    return TerrainGeneratorCfg(
        class_type=LocoTerrainGenerator,
        seed=seed,
        curriculum=True,
        size=(TILE, TILE),
        border_width=2.0,
        border_height=0.0,
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=horizontal_scale,
        vertical_scale=0.005,
        slope_threshold=WALL_SLOPE,
        sub_terrains={k: LocoTerrainCfg(kind=k, proportion=p, **tk) for k, p in props.items() if p > 0},
        use_cache=False,
    )


def terrain_importer_cfg(gen: TerrainGeneratorCfg, max_init_level: int = 0) -> TerrainImporterCfg:
    import isaaclab.sim as sim_utils

    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=gen,
        max_init_terrain_level=max_init_level,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        visual_material=None,
        debug_vis=False,
    )


# How HeightMap interpolates between the heightfield's samples. "tri": the simulator's own surface, each cell two planar
# triangles split along its (x0, y0)-(x1, y1) diagonal, as Newton's heightfield contacts
# (newton/_src/utils/heightfield.py get_triangle_shape_from_heightfield) and MuJoCo's hfield do. "bilinear" differs from
# it wherever a cell's corners are not coplanar, by up to the cell's twist (h00 + h11 - h01 - h10) / 2 at its centre:
# 25-75 cm in 3-12 % of the cells of slats, beams, pallets and random stones at level 8. The released policies and
# encoders use "tri". One setting per process: scripts/train_policy.py / evaluate.py --terrain_interp; the MuJoCo tools
# always use "tri".
INTERP = "bilinear"


def set_interp(mode: str):
    global INTERP
    if mode not in ("bilinear", "tri"):
        raise ValueError(f"terrain interpolation {mode!r}: bilinear or tri")
    INTERP = mode


def _tri_gap(t, upper, a_u, b_u, a_v, b_v, h00, h01, h10, h11, oz, uz):
    """tri_raycast_np: the ray's height minus the plane of the cell's triangle (upper: v > u) at ray parameter t."""
    u, v = a_u + b_u * t, a_v + b_v * t
    z = np.where(upper, h00 + v * (h10 - h00) + u * (h11 - h10), h00 + u * (h01 - h00) + v * (h11 - h01))
    return oz + t * uz - z


def tri_raycast_np(
    h: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    o: np.ndarray,
    dirs: np.ndarray,
    tmin: float,
    tmax: float,
    void: float | None = None,
) -> np.ndarray:
    """Exact first hits of rays on the simulator's surface: heights ``h`` (rows y, cols x) from (x0, y0) every (dx, dy),
    each cell two triangles split along its (x0, y0)-(x1, y1) diagonal (as INTERP "tri"). Rays from ``o`` ((3,) or
    (n, 3)) along unit ``dirs`` (n, 3), ranges within [tmin, tmax], -1: no hit. Off the field: no ground (``void`` None)
    or a floor at ``void``. Each ray walks the cells its path crosses in order, and in each cell, on each side of the
    diagonal, the gap between ray and plane is linear: its first zero is the hit. A march in fixed steps would pass
    through a slat or a stone's corner between two samples and return a later hit."""
    h = np.asarray(h, np.float64)
    d = np.asarray(dirs, np.float64)
    n = len(d)
    o = np.broadcast_to(np.asarray(o, np.float64), (n, 3))
    ox, oy, oz, ux, uy, uz = o[:, 0], o[:, 1], o[:, 2], d[:, 0], d[:, 1], d[:, 2]
    nr, nc = h.shape
    x1, y1 = x0 + (nc - 1) * dx, y0 + (nr - 1) * dy
    out = np.full(n, -1.0)

    def slab(p, u, lo, hi):  # the t interval with lo <= p + t u <= hi
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (lo - p) / u, (hi - p) / u
        inside = (p >= lo) & (p <= hi)
        return (
            np.where(u != 0, np.minimum(a, b), np.where(inside, -np.inf, np.inf)),
            np.where(u != 0, np.maximum(a, b), np.where(inside, np.inf, -np.inf)),
        )

    txa, txb = slab(ox, ux, x0, x1)
    tya, tyb = slab(oy, uy, y0, y1)
    ta, tb = np.maximum(np.maximum(txa, tya), tmin), np.minimum(np.minimum(txb, tyb), tmax)
    on = ta <= tb  # the ray crosses the field within [tmin, tmax]
    tv = np.full(n, np.inf)
    if void is not None:  # the floor off the field: where the ray is below it and off the field
        with np.errstate(divide="ignore", invalid="ignore"):
            tv = np.where(uz < 0, (void - oz) / uz, np.inf)
        before = (tv >= tmin) & (tv <= tmax) & (~on | (tv < ta))
        out[before] = tv[before]
    t0 = ta.copy()
    act = np.nonzero(on & (out < 0))[0]
    eps = 1e-9
    c = np.clip(np.floor((ox + (t0 + eps) * ux - x0) / dx), 0, nc - 2).astype(np.int64)
    r = np.clip(np.floor((oy + (t0 + eps) * uy - y0) / dy), 0, nr - 2).astype(np.int64)
    while len(act):
        i, ci, ri, s0 = act, c[act], r[act], t0[act]
        xc, yc = x0 + ci * dx, y0 + ri * dy
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(ux[i] > 0, (xc + dx - ox[i]) / ux[i], np.where(ux[i] < 0, (xc - ox[i]) / ux[i], np.inf))
            ty = np.where(uy[i] > 0, (yc + dy - oy[i]) / uy[i], np.where(uy[i] < 0, (yc - oy[i]) / uy[i], np.inf))
        s1 = np.minimum(np.minimum(tx, ty), tb[i])
        h00, h01, h10, h11 = h[ri, ci], h[ri, ci + 1], h[ri + 1, ci], h[ri + 1, ci + 1]
        a_u, b_u = (ox[i] - xc) / dx, ux[i] / dx  # local u = a_u + b_u t, v = a_v + b_v t
        a_v, b_v = (oy[i] - yc) / dy, uy[i] / dy
        with np.errstate(divide="ignore", invalid="ignore"):
            td = np.where(b_u != b_v, -(a_u - a_v) / (b_u - b_v), np.inf)  # where the ray crosses the diagonal u = v
        sm = np.where((td > s0) & (td < s1), td, s1)

        def gap(t, upper):  # ray height minus the plane of the triangle (upper: v > u) at t
            return _tri_gap(t, upper, a_u, b_u, a_v, b_v, h00, h01, h10, h11, oz[i], uz[i])  # noqa: B023

        hit = np.full(len(i), -1.0)
        for lo, hi in ((s0, sm), (sm, s1)):
            mid = 0.5 * (lo + hi)
            upper = (a_v + b_v * mid) > (a_u + b_u * mid)
            g0, g1 = gap(lo, upper), gap(hi, upper)
            new = (hit < 0) & (hi > lo) & (g0 <= 0)
            hit = np.where(new, lo, hit)
            new = (hit < 0) & (hi > lo) & (g1 <= 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                hit = np.where(new, lo + (hi - lo) * g0 / (g0 - g1), hit)
        found = hit >= 0
        out[i[found]] = hit[found]
        go = ~found & (s1 < tb[i] - eps)
        step_x, step_y = go & (tx <= ty + eps), go & (ty <= tx + eps)
        c[i] += np.where(step_x, np.sign(ux[i]).astype(np.int64), 0)
        r[i] += np.where(step_y, np.sign(uy[i]).astype(np.int64), 0)
        t0[i] = s1
        go &= (c[i] >= 0) & (c[i] <= nc - 2) & (r[i] >= 0) & (r[i] <= nr - 2)
        act = i[go]
    if void is not None:  # after the field: the floor, if nothing on the field was hit first
        after = (out < 0) & (tv >= tmin) & (tv <= tmax) & on & (tv > tb)
        out[after] = tv[after]
    return out


class HeightMap:
    """Differentiable queries of the simulator's heightfield in world coordinates, interpolated as ``INTERP`` says."""

    def __init__(self, heights: torch.Tensor, x0: float, y0: float, dx: float, dy: float):
        self.h = heights  # (nrow = y, ncol = x)
        self.x0, self.y0, self.dx, self.dy = x0, y0, dx, dy
        self.nrow, self.ncol = heights.shape
        # the simulator has no ground beyond the heightfield: report a drop there, not the edge height
        self.void = float(heights.min()) - 1.0

    @staticmethod
    def from_newton(model, device: str) -> HeightMap:
        import newton

        types = model.shape_type.numpy()
        idx = np.nonzero(types == int(newton.GeoType.HFIELD))[0]
        if len(idx) != 1:
            raise RuntimeError(f"expected one heightfield shape, found {len(idx)}")
        i = int(idx[0])
        hf = model.shape_source[i]
        tf = model.shape_transform.numpy()[i]
        if not np.allclose(tf[3:7], [0, 0, 0, 1], atol=1e-6):
            raise RuntimeError(f"rotated heightfield not supported: {tf}")
        z = hf.min_z + hf.data.astype(np.float32) * (hf.max_z - hf.min_z) + tf[2]
        dx, dy = 2 * hf.hx / (hf.ncol - 1), 2 * hf.hy / (hf.nrow - 1)
        return HeightMap(torch.tensor(z, device=device), tf[0] - hf.hx, tf[1] - hf.hy, dx, dy)

    def blurred(self, sigma_m: float) -> HeightMap:
        """Gaussian-smoothed copy (separable, edge-replicated); gradients spread over ~3 sigma around edges."""
        s = sigma_m / self.dx
        r = int(3 * s) + 1
        x = torch.arange(-r, r + 1, device=self.h.device, dtype=torch.float32)
        k = torch.exp(-0.5 * (x / s) ** 2)
        k = k / k.sum()
        h = self.h[None, None]
        h = F.conv2d(F.pad(h, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
        h = F.conv2d(F.pad(h, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
        return HeightMap(h[0, 0], self.x0, self.y0, self.dx, self.dy)

    def nearest(self, xy: torch.Tensor) -> torch.Tensor:
        """Value of the cell nearest to world ``xy`` (..., 2), NaN off the field; no gradient (maps of labels, not
        heights)."""
        c = torch.round(torch.nan_to_num((xy[..., 0].detach() - self.x0) / self.dx, nan=-1.0))
        r = torch.round(torch.nan_to_num((xy[..., 1].detach() - self.y0) / self.dy, nan=-1.0))
        inside = (c >= 0) & (c <= self.ncol - 1) & (r >= 0) & (r <= self.nrow - 1)
        v = self.h[r.clamp(0, self.nrow - 1).long(), c.clamp(0, self.ncol - 1).long()]
        return torch.where(inside, v, torch.full_like(v, float("nan")))

    def __call__(self, xy: torch.Tensor) -> torch.Tensor:
        """Height at world ``xy`` (..., 2); gradients w.r.t. xy are the local slope. ``void`` off the field."""
        u_raw = torch.nan_to_num((xy[..., 0] - self.x0) / self.dx, nan=0.0)
        v_raw = torch.nan_to_num((xy[..., 1] - self.y0) / self.dy, nan=0.0)
        inside = (u_raw >= 0) & (u_raw <= self.ncol - 1) & (v_raw >= 0) & (v_raw <= self.nrow - 1)
        u, v = u_raw.clamp(0, self.ncol - 1.001), v_raw.clamp(0, self.nrow - 1.001)
        c0, r0 = u.detach().floor().long(), v.detach().floor().long()
        fu, fv = u - c0, v - r0
        h = self.h
        h00, h01 = h[r0, c0], h[r0, c0 + 1]  # h01: the next sample in x, h10: in y
        h10, h11 = h[r0 + 1, c0], h[r0 + 1, c0 + 1]
        if INTERP == "tri":  # (h00, h01, h11) where fu >= fv, (h00, h11, h10) where fv > fu
            z = torch.where(
                fv > fu, h00 + fv * (h10 - h00) + fu * (h11 - h10), h00 + fu * (h01 - h00) + fv * (h11 - h01)
            )
        else:
            z = (h00 * (1 - fu) + h01 * fu) * (1 - fv) + (h10 * (1 - fu) + h11 * fu) * fv
        return torch.where(inside, z, torch.full_like(z, self.void))
