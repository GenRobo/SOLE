"""The simulated head sensors on simple terrain: ranges, point clouds and the map grid's frame."""

import math

import pytest
import torch

import sole.terrain.terrain as terrain
from sole.encoder.grid import CELL, GRID_X0, GRID_Y0, NX, NY
from sole.encoder.raycast import raycast, raycast_masked
from sole.encoder.rigs import encoder_rig, flat_rig, sample_rigs, walk_ground
from sole.encoder.sensors import (
    DEPTH_RES,
    LIDAR_RAYS,
    SCAN_RAYS,
    lift_points,
    mid360_angles,
    render_scans,
    sensor_robot,
)


@pytest.fixture(params=["bilinear", "tri"])
def interp(request):
    prev = terrain.INTERP
    terrain.set_interp(request.param)
    yield request.param
    terrain.set_interp(prev)


def test_raycast_flat(flat, interp):
    o = torch.tensor([[0.3, -0.2, 1.0]]).expand(50, 3)
    a = torch.linspace(0.0, 1.2, 50)  # from straight down to 69 deg off
    d = torch.stack((a.sin(), torch.zeros(50), -a.cos()), -1)
    t = raycast(flat, o, d)
    assert torch.allclose(t, 1.0 / a.cos(), atol=1e-3)
    t2 = raycast_masked(flat, o, d, mask=torch.arange(50) % 2 == 0, tcap=torch.full((50,), 1.5))
    want = torch.where((torch.arange(50) % 2 == 0) & (1.0 / a.cos() <= 1.5), 1.0 / a.cos(), torch.tensor(-1.0))
    assert torch.allclose(t2, want, atol=1e-3)


def test_raycast_step_face(step, interp):
    """A horizontal ray hits the step's face 0.1 m above the lower ground."""
    t = raycast(step, torch.tensor([[0.0, 0.0, 0.1]]), torch.tensor([[1.0, 0.0, 0.0]]))
    assert 0.77 < float(t) < 0.83


def test_mid360_refuses_more_rays_than_a_sweep():
    with pytest.raises(AssertionError):
        mid360_angles((1, SCAN_RAYS + 1), "cpu")


def test_scans_on_flat_ground(flat):
    g = torch.Generator().manual_seed(0)
    B, Fr = 2, 3
    st, yaw = torch.zeros(B, 2), torch.tensor([0.0, 1.0])
    rig = encoder_rig(sample_rigs(flat, st, yaw, torch.zeros(B), Fr, g, mount_err=True, deskew=True, imu=True), g)
    assert rig["p"].shape == (B, Fr, 3) and rig["depth_art"]["lat"].shape == (B, Fr)
    (lp, lok, l_id), (dp, dok, d_id) = render_scans(flat, rig["R"], rig["p"], rig, g, LIDAR_RAYS, 0.5, True)
    assert (
        (l_id, d_id) == (0, 1)
        and lp.shape == (B, Fr, LIDAR_RAYS, 3)
        and dp.shape == (B, Fr, DEPTH_RES[0] * DEPTH_RES[1], 3)
    )
    assert 0.3 < lok.float().mean() < 0.95 and 0.2 < dok.float().mean() < 0.95
    assert lp[lok][:, 2].abs().quantile(0.9) < 0.1  # points on the ground, up to noise, mount and IMU errors
    P = lift_points([(lp, lok, 0), (dp, dok, 1)], rig)
    x, y = P["xyz"][:, 0], P["xyz"][:, 1]
    assert (
        (x >= GRID_X0).all()
        and (x < GRID_X0 + NX * CELL).all()
        and (y >= GRID_Y0).all()
        and (y < GRID_Y0 + NY * CELL).all()
    )
    assert P["xyz"][:, 2].abs().quantile(0.9) < 0.12  # heights relative to the stance ground
    flat_P = lift_points(
        [(q.reshape(B * Fr, 1, *q.shape[2:]), m.reshape(B * Fr, 1, -1), s) for q, m, s in ((lp, lok, 0),)],
        flat_rig(rig),
    )
    assert flat_P["B"] == B * Fr


def test_walk_ground_flat(flat):
    xy, psi = torch.zeros(2, 4, 2), torch.zeros(2, 4)
    now = torch.tensor([[True, False, False, False]] * 2)
    assert torch.equal(walk_ground(flat, xy, psi, torch.zeros(2), now), torch.zeros(2, 4))


def test_sensor_robot_ranges():
    sr = sensor_robot(1000, "cpu", torch.Generator().manual_seed(1), True, True, True, deskew=True, imu=True)
    assert 0.01 <= sr["lidar_noise"].min() and sr["lidar_noise"].max() <= 0.03
    assert sr["deskew"].norm(dim=-1).max() <= 0.15 + 1e-6
    assert sr["imu_bias"].abs().max() <= 0.017 and math.isclose(float(sr["odo_scale"].min()), 0.5, abs_tol=0.01)
