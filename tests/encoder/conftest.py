"""Fixtures of the encoder unit tests: a flat and a stepped terrain."""

import pytest
import torch

from sole.terrain.terrain import HeightMap


@pytest.fixture
def flat():
    return HeightMap(torch.zeros(241, 241), -3.0, -3.0, 0.025, 0.025)


@pytest.fixture
def step():
    """Flat ground with a 0.2 m step up at x = 0.8 m."""
    x = -3.0 + 0.025 * torch.arange(241)
    return HeightMap((0.2 * (x > 0.8).float())[None].expand(241, -1).contiguous(), -3.0, -3.0, 0.025, 0.025)
