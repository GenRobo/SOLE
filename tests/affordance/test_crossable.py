"""Crossable-tile filter on hand-made tiles, with a label model that calls every patch a foothold."""

import numpy as np
import pytest
import torch

from sole.terrain import crossable as cr

S = 0.1  # tile grid [m]
HP = 1.5  # half the platform width [m]


class Everywhere(torch.nn.Module):
    """A label model with A = 0.99 everywhere: only steps, rises and pits decide."""

    def prob(self, patch, cond):
        return torch.full(patch.shape[:-1], 0.99)


def _tile() -> np.ndarray:
    n = int(8.0 / S) + 1
    return np.zeros((n, n), dtype=np.float32)


def _grid(z: np.ndarray):
    x = (np.arange(z.shape[0]) - (z.shape[0] - 1) / 2) * S
    return np.meshgrid(x, x, indexing="ij")


def test_flat_tile_is_crossable():
    ok, info = cr.crossable(_tile(), S, HP, Everywhere(), dev="cpu")
    assert ok.shape == (cr.N_DIRS,) and ok.all()
    assert info["reach"].shape == (2 * info["n"] + 1,) * 2


def test_moat_blocks_every_direction():
    z = _tile()
    gx, gy = _grid(z)
    r = np.maximum(np.abs(gx), np.abs(gy))
    z[(r > 1.6) & (r < 2.6)] = -1.0  # 1 m wider than a step, 1 m deeper than a step
    ok, _ = cr.crossable(z, S, HP, Everywhere(), dev="cpu")
    assert not ok.any()


@pytest.mark.parametrize("width,crossable", [(0.5, True), (1.2, False)])
def test_gap_along_x(width, crossable):
    z = _tile()
    gx, _ = _grid(z)
    z[(gx > 2.0) & (gx < 2.0 + width)] = -1.0
    ok, _ = cr.crossable(z, S, HP, Everywhere(), dev="cpu")
    assert bool(ok[0]) == crossable  # direction 0 walks along +x
    assert ok[cr.N_DIRS // 2]  # -x has no gap


def test_pit_floor_needs_both_sides():
    z = torch.zeros(40, 40)
    z[18:22] = -0.6  # a trench along y: higher ground on both sides along x
    pit = cr.pit_floor(z, 0.05)
    assert pit[18:22].all() and not pit[:18].any() and not pit[22:].any()
    step = torch.zeros(40, 40)
    step[20:] = -0.6  # a step down: higher on one side only
    assert not cr.pit_floor(step, 0.05).any()
