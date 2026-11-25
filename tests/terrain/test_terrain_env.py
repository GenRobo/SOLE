"""Unit tests of the terrain lookups and the terrain sampler. CPU only, no simulator."""

from __future__ import annotations

import numpy as np
import torch

import sole.terrain.terrain as terrain
from sole.terrain.sampler import TerrainSGS, episode_success
from sole.terrain.terrain import HeightMap, kind_tile_map, pit_floor_map


def _ramp():
    y, x = torch.meshgrid(torch.arange(21.0), torch.arange(31.0), indexing="ij")
    return HeightMap((0.1 * x + 0.05 * y) * 0.1, -1.0, -0.5, 0.1, 0.1)


def test_heightmap_surfaces():
    hm = _ramp()
    xy = torch.tensor([[0.33, 0.21], [1.57, 1.31], [-1.5, 0.0], [5.0, 0.0], [0.0, -0.7]])
    for mode in ("tri", "bilinear"):
        terrain.set_interp(mode)
        z = hm(xy)
        # on a plane both surfaces are the plane; off the field the void below the lowest point
        assert torch.allclose(z[:2], 0.1 * (xy[:2, 0] + 1.0) + 0.05 * (xy[:2, 1] + 0.5), atol=1e-6)
        assert (z[2:] == hm.void).all() and hm.void == float(hm.h.min()) - 1.0
    terrain.set_interp("bilinear")
    n = hm.nearest(torch.cat((xy, torch.tensor([[float("nan"), 0.0]]))))
    assert torch.isnan(n[2:]).all() and torch.isfinite(n[:2]).all()
    assert torch.allclose(hm.blurred(0.2).h[8:-8, 8:-8], hm.h[8:-8, 8:-8], atol=1e-5)  # a plane stays a plane


def test_tri_surface_is_the_simulators():
    """A twisted cell: "tri" splits it along its (x0, y0)-(x1, y1) diagonal, bilinear does not."""
    h = torch.tensor([[0.0, 0.0], [0.0, 1.0]])  # h[row y, col x]: only the (x1, y1) corner raised
    hm = HeightMap(h, 0.0, 0.0, 1.0, 1.0)
    p = torch.tensor([[0.75, 0.25]])
    terrain.set_interp("tri")
    assert torch.allclose(hm(p), torch.tensor([0.25]))
    terrain.set_interp("bilinear")
    assert torch.allclose(hm(p), torch.tensor([0.1875]))


def test_ray_cast_hits_plane():
    hm = _ramp()
    d = np.array([[0.0, 0.0, -1.0], [0.6, 0.0, -0.8]])
    t = terrain.tri_raycast_np(hm.h.numpy(), hm.x0, hm.y0, hm.dx, hm.dy, np.array([0.0, 0.5, 2.0]), d, 0.0, 10.0)
    hit = np.array([0.0, 0.5, 2.0]) + t[:, None] * d
    assert np.allclose(hit[:, 2], 0.1 * (hit[:, 0] + 1.0) + 0.05 * (hit[:, 1] + 0.5), atol=1e-6)


def test_pit_and_kind_maps():
    hm = HeightMap(torch.zeros(41, 41), 0.0, 0.0, 0.1, 0.1)
    rim = np.full((11, 11), -np.inf)
    rim[3:6, 3:6] = 0.2
    pit = pit_floor_map(hm, [(1.0, 1.0, 0.1, rim)])
    assert torch.isnan(pit.nearest(torch.tensor([[3.5, 3.5]]))).all()  # off the held-out tile
    assert pit.nearest(torch.tensor([[1.4, 1.4]])).item() == np.float16(0.2)
    assert torch.isneginf(pit.nearest(torch.tensor([[1.0, 1.0]]))).all()
    big = HeightMap(torch.zeros(41, 81), 0.0, 0.0, 0.5, 0.5)  # 40 x 20 m: two 8 m tiles side by side
    origins = torch.tensor([[[4.0, 4.0, 0.0], [12.0, 4.0, 0.0]]])
    m = kind_tile_map(big, origins, torch.tensor([0, 1]), ["flat", "stairs_up"], ["stairs_up"])
    assert m.nearest(torch.tensor([[12.0, 4.0]])).item() == 1 and m.nearest(torch.tensor([[4.0, 4.0]])).item() == 0


def test_sampler_warmup_and_draws():
    rows, kinds = 4, 3
    tile_cell = torch.tensor([k * rows + lv for lv in range(rows) for k in range(kinds)])
    sgs = TerrainSGS(tile_cell, kinds * rows, torch.arange(kinds * rows) % rows == 0)
    p = sgs.probabilities()
    assert torch.allclose(p.sum(), torch.tensor(1.0)) and (p[torch.arange(kinds * rows) % rows != 0] == 0).all()
    torch.manual_seed(0)
    cells, tiles = sgs.draw(500)
    assert (cells % rows == 0).all() and torch.equal(tile_cell[tiles], cells)
    for _ in range(40):  # every episode succeeds: the warm-up ends and the harder levels get drawn
        cells, _ = sgs.draw(200)
        sgs.record(cells, torch.ones(200))
    assert not bool(sgs.warming) and (sgs.draw(500)[0] % rows != 0).any()
    ok = episode_success(
        torch.tensor([True, False, False, False]),
        torch.tensor([True, False, False, True]),
        torch.tensor([0.0, 2.0, 0.5, 3.0]),
        torch.ones(4),
        torch.tensor([False, False, False, False]),
    )
    assert ok.tolist() == [True, True, False, False]
