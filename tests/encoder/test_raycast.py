"""The ray walk's block skips (sole.encoder.raycast) against the walk through every cell."""

import pytest
import torch

import sole.encoder.raycast as rc
import sole.terrain.terrain as terrain
from sole.terrain.terrain import HeightMap


@pytest.fixture
def tri():
    was = terrain.INTERP
    terrain.INTERP = "tri"
    yield
    terrain.INTERP = was


def _rays(n: int, g):
    o = torch.rand(n, 3, generator=g) * torch.tensor([5.0, 3.0, 2.5]) - torch.tensor([0.5, 0.5, 0.3])
    o[: n // 4, :2] = (o[: n // 4, :2] / 0.025).round() * 0.025  # on the samples' lines, where a step can go wrong
    d = torch.randn(n, 3, generator=g)
    d[: n // 8, 0] = 0.0  # along an axis
    d[n // 8 : n // 4, :2] = 0.0  # straight down or up
    return o, torch.nn.functional.normalize(d, dim=-1)


@pytest.mark.parametrize("size", [(161, 97), (130, 131), (18, 40)])
def test_ray_walk_with_peaks_hits_the_same(tri, monkeypatch, size):
    """Skipping the blocks a ray stays above changes no hit, on rough ground with slabs, slats and voids."""
    g = torch.Generator().manual_seed(size[0])
    h = 0.05 * torch.rand(size, generator=g)
    h[:, 20:24] = 0.6
    h[8:12] = -5.0
    h[:, 30] = 1.2
    h = torch.where(torch.rand(size, generator=g) > 0.995, 1.0, h)
    hm = HeightMap(h, 0.0, 0.0, 0.025, 0.025)
    o, d = _rays(20000, g)
    t = rc.raycast(hm, o, d, tmax=4.0)
    flat = [torch.full_like(p, 1.0e30) for p in rc.peaks(hm)]  # peaks no ray stays above: the plain walk
    monkeypatch.setattr(rc, "peaks", lambda hm: flat)
    plain = rc.raycast(hm, o, d, tmax=4.0)
    assert (plain > 0).sum() > 500
    assert torch.equal(t > 0, plain > 0)
    assert torch.allclose(t, plain, atol=1e-5)


def test_block_peaks_cover_their_cells():
    h = torch.rand(23, 41)
    for n in rc.BLOCKS:
        p = rc.block_peaks(h, n)
        for r in range(22):
            for c in range(40):
                assert p[r // n, c // n] >= h[r : r + 2, c : c + 2].max()
