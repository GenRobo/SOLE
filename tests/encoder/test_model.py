"""The SOLE encoder network: its layout, what it refuses to build, the released checkpoints, the yaw channels."""

import math

import pytest
import torch
from encoder_fixtures import released_encoder

from sole.encoder.grid import CELL, GRID_X0, GRID_Y0, NX, NY
from sole.encoder.model import S_YAWS, TD_DIM, SoleEncoder, check_encoder_sensors, recurrent_sequence, yaw_interp

RECIPE = {"trunk": "rnn", "encoder": "voxel", "motion": True, "yaw_cond": True, "pattern": "mid360"}


def _points(B: int, n: int) -> dict:
    g = torch.Generator().manual_seed(0)
    x, y = GRID_X0 + NX * CELL * torch.rand(B * n, generator=g), GRID_Y0 + NY * CELL * torch.rand(B * n, generator=g)
    z = 0.1 * torch.randn(B * n, generator=g)
    b = torch.arange(B).repeat_interleave(n)
    cell = (
        b * NX * NY
        + ((x - GRID_X0) / CELL).long().clamp(0, NX - 1) * NY
        + ((y - GRID_Y0) / CELL).long().clamp(0, NY - 1)
    )
    return {
        "xyz": torch.stack((x, y, z), -1),
        "age": torch.zeros(B * n),
        "sensor": torch.zeros(B * n),
        "b": b,
        "cell": cell,
        "B": B,
        "frame": torch.zeros_like(b),
    }


def test_layout():
    m = SoleEncoder.from_args(RECIPE)
    assert sum(p.numel() for p in m.parameters()) == 687_559
    assert m.trunk.enc.nz == 40 and m.trunk.ch == 32 and not m.trunk.enc.split


@pytest.mark.parametrize(
    "bad",
    [
        {"trunk": "window"},
        {"encoder": "pillar"},
        {"motion": False},
        {"yaw_cond": False},
        {"voxel_split": True},
        {"depth_res": [128, 80]},
        {"motion": None},
    ],
)
def test_refuses_other_layouts(bad):
    a = {**RECIPE, **bad}
    if bad == {"motion": None}:
        del a["motion"]
    with pytest.raises(ValueError):
        SoleEncoder.from_args(a)


@pytest.mark.parametrize("bad", [{"pattern": "uniform"}, {"sensor_cal": "a"}])
def test_refuses_other_sensors(bad):
    with pytest.raises(ValueError):
        check_encoder_sensors({**RECIPE, **bad})


@pytest.mark.parametrize("name", ["sole", "heights_only"])
@torch.no_grad()
def test_released_checkpoint(name):
    ck = torch.load(released_encoder(name), map_location="cpu", weights_only=False)
    m = SoleEncoder.from_args(ck["args"])
    m.load_state_dict(ck["model"])  # strict: every key, every shape
    check_encoder_sensors(ck["args"])
    B, Fr = 2, 3
    rig = {"p": torch.zeros(B, Fr, 3), "psi": torch.zeros(B, Fr)}
    res, err = recurrent_sequence(m.trunk, _points(B * Fr, 2000), rig, range(Fr))
    assert [t for t, _ in res] == [2, 1, 0] and err.shape == (B, Fr - 1, 4)
    mu, lv, s = m.head(res[-1][1], torch.zeros(B, TD_DIM))
    assert mu.shape == lv.shape == s.shape == (B, NX, NY) and torch.isfinite(mu).all() and torch.isfinite(s).all()


def test_yaw_interp():
    S4 = torch.rand(5, 4)
    for k, yaw in enumerate(S_YAWS):
        assert torch.allclose(yaw_interp(S4, torch.full((5,), yaw)), S4[:, k], atol=1e-6)
        assert torch.allclose(yaw_interp(S4, torch.full((5,), yaw + math.pi)), S4[:, k], atol=1e-5)  # pi-periodic
    mid = yaw_interp(S4, torch.full((5,), S_YAWS[0] + math.pi / 8))
    assert torch.allclose(mid, 0.5 * (S4[:, 0] + S4[:, 1]), atol=1e-6)


def test_head_default_yaw():
    m = SoleEncoder()
    f, td = torch.randn(2, 32, NX, NY), torch.randn(2, TD_DIM)
    for a, b in zip(m.head(f, td), m.head(f, td, torch.zeros(2))):
        assert torch.equal(a, b)
