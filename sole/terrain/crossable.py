"""Crossable-tile filter: can a G1 cross a terrain tile, judged by the label model?

A cell of a 4 cm grid is a foothold when the affordance A of a nominal touchdown on the cell's own height is at least
``SAFE`` at some sole yaw within 45 deg of the walking direction, also with the foot ``PRECISION`` cells off, and the
cell is not a pit floor. Footholds are linked by steps of at most ``STEP_MAX`` (either foot) that rise or drop at most
``RISE_MAX``. A walking direction is crossable when such steps lead from the spawn platform to ``GOAL`` m out (the
evaluation's success distance) within a corridor of +-``CORRIDOR`` m around the line from the spawn; a tile is checked
in ``N_DIRS`` directions. The limits are what a height-map policy does (it leaps the 0.55 m gaps of the hardest gap
tiles) and how precisely a foot can be placed, so a tile that fails is one no gait crosses.

sole.terrain.terrain redraws tiles that are crossable in too few directions (``crossable_prior``, ``crossable_min``).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from sole.affordance.label_model import PATCH_BLUR, nominal_affordance

GRID = 0.04  # foothold grid [m]
STEP_MAX = 0.8  # between successive footholds [m]: the policy's leaps over gaps (99th percentile of its steps 0.9 m)
RISE_MAX = 0.30  # height change between successive footholds [m]
SAFE = 0.5
N_DIRS = 16
CORRIDOR = 0.6  # half-width of the walking corridor [m]
GOAL = 3.5  # distance from the spawn [m]
PIT_RISE, PIT_REACH = 0.5, 0.8  # a pit floor: terrain this much higher on both sides within this distance [m]
# grid cells (4-6 cm) a foot may land off and the foothold still hold, at the same yaw: the landing error against the
# planned footstep is ~6 cm, the deployable map's height error 3-5 cm
PRECISION = 1

_OFFSETS: dict[tuple[str, int], torch.Tensor] = {}


def pit_floor(z: torch.Tensor, step: float) -> torch.Tensor:
    """Cells of a (G, G) height grid at the bottom of a pit: terrain at least PIT_RISE higher on both sides along x or
    along y within PIT_REACH. Pit floors are holes, not ground: they are flat, so the label model alone calls them
    footholds, and a sloped beam or boulder can lead down to one. A stair is higher on one side only."""
    hi = []
    for dim in (0, 1):
        fwd, bwd = torch.full_like(z, -1e9), torch.full_like(z, -1e9)
        for k in range(1, int(round(PIT_REACH / step)) + 1):
            n = z.shape[dim] - k
            fwd.narrow(dim, 0, n).copy_(torch.maximum(fwd.narrow(dim, 0, n), z.narrow(dim, k, n)))
            bwd.narrow(dim, k, n).copy_(torch.maximum(bwd.narrow(dim, k, n), z.narrow(dim, 0, n)))
        hi.append((fwd >= z + PIT_RISE) & (bwd >= z + PIT_RISE))
    return hi[0] | hi[1]


def _offsets(n: int, dev) -> torch.Tensor:
    """Grid offsets (K, 2) within STEP_MAX, n = STEP_MAX / GRID cells."""
    key = (str(dev), n)
    if key not in _OFFSETS:
        g = torch.arange(-n, n + 1)
        o = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        _OFFSETS[key] = o[((o**2).sum(-1) <= n * n) & ((o**2).sum(-1) > 0)].to(dev)
    return _OFFSETS[key]


@torch.no_grad()
def crossable(
    z: np.ndarray, s: float, hp: float, model, dev: str = "cuda", precision: int | None = None
) -> tuple[np.ndarray, dict]:
    """Which of the N_DIRS walking directions of a tile are crossable.

    ``z`` (W, L): the tile's heights [m] on an ``s``-spaced grid (x along the first axis, as sole.terrain.terrain
    builds it), spawn at the centre, ``hp`` half the platform width, ``model`` a LabelModel, ``precision`` overrides
    PRECISION. Returns a bool array (N_DIRS,) and, for figures, the maps behind it: "S" the affordance over the best
    yaw, "reach" the cells reached, both (G, G) on the GRID-spaced grid of half-width "n" cells."""
    from sole.terrain.terrain import HeightMap  # sole.terrain.terrain imports this module

    W, L = z.shape
    hm = HeightMap(torch.tensor(z.T, dtype=torch.float32, device=dev), 0.0, 0.0, s, s)  # HeightMap rows are y
    hb = hm.blurred(PATCH_BLUR)
    cx, cy = 0.5 * (W - 1) * s, 0.5 * (L - 1) * s
    n = int(min(cx, cy) / GRID)
    g = torch.arange(-n, n + 1, device=dev, dtype=torch.float32) * GRID
    gi, gj = torch.meshgrid(g, g, indexing="ij")  # offsets from the spawn along x, y
    P = torch.stack((cx + gi, cy + gj), -1)  # (G, G, 2)
    G = P.shape[0]
    zc = hb(P)
    zr = hm(P)
    yaws = torch.arange(N_DIRS, device=dev, dtype=torch.float32) * (2 * math.pi / N_DIRS)
    S = torch.stack(
        [nominal_affordance(model, hb, P, torch.full((G, G), float(w), device=dev), zc) for w in yaws]
    )  # (D, G, G)
    pr = PRECISION if precision is None else precision
    if pr:  # erode each yaw's footholds by the placement error
        S = -torch.nn.functional.max_pool2d(-S[:, None], 2 * pr + 1, stride=1, padding=pr)[:, 0]
    k45 = N_DIRS // 8  # yaws within 45 deg
    S_dir = torch.stack([S[[(k + j) % N_DIRS for j in range(-k45, k45 + 1)]].max(0).values for k in range(N_DIRS)])
    along = gi[None] * torch.cos(yaws)[:, None, None] + gj[None] * torch.sin(yaws)[:, None, None]
    across = -gi[None] * torch.sin(yaws)[:, None, None] + gj[None] * torch.cos(yaws)[:, None, None]
    safe = (S_dir >= SAFE) & ~pit_floor(zr, GRID)[None] & (across.abs() <= CORRIDOR) & (along >= -0.3)
    reach = safe & (torch.maximum(gi.abs(), gj.abs()) <= hp - 0.15)[None]  # start on the platform
    goal = along >= GOAL
    off = _offsets(int(STEP_MAX / GRID), dev)
    compat = []  # per offset: the cells a step of that offset may end on (height change within RISE_MAX)
    for di, dj in off.tolist():
        a = slice(max(di, 0), G + min(di, 0)), slice(max(dj, 0), G + min(dj, 0))
        b = slice(max(-di, 0), G + min(-di, 0)), slice(max(-dj, 0), G + min(-dj, 0))
        compat.append((a, b, (zr[a] - zr[b]).abs() <= RISE_MAX))
    for _ in range(200):
        new = torch.zeros_like(reach)
        for a, b, ok in compat:
            new[:, a[0], a[1]] |= reach[:, b[0], b[1]] & ok
        nxt = reach | (new & safe)
        if bool((nxt == reach).all()) or bool((nxt & goal).any((1, 2)).all()):
            reach = nxt
            break
        reach = nxt
    ok = (reach & goal).any((1, 2)).cpu().numpy()
    S_any = torch.where(pit_floor(zr, GRID), 0.0, S.max(0).values)
    return ok, {"S": S_any.cpu().numpy(), "reach": reach.any(0).cpu().numpy(), "grid": GRID, "n": n}
