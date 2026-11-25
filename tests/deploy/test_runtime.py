"""The deployable runtime (sole.deploy.runtime) on its own: its input layout is training's, the touchdown patch's picks
follow the first-index tie rule, the affordance is unread without the patch, its ONNX export runs as torch does, and the
torch helpers agree with the robot's numpy ones (onrobot.runtime)."""

import math
import os

import numpy as np
import pytest
import torch

from onrobot.runtime import Mount, voxelize
from sole.deploy import runtime as rt
from sole.deploy.export import PolicyGraph, export_onnx
from sole.encoder.grid import CELL, GRID_X0, GRID_Y0, H_CLAMP, NX, NY
from sole.encoder.online import CX, CY, quantize_sigma
from sole.encoder.sensors import WAIST, rot_rpy
from sole.policy.inputs import goal_dim, patch_dim
from sole.policy.mdp import MAP_GRID, NOMINAL_PELVIS, PROPRIO_DIM
from sole.policy.networks import Policy, QueryHead

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
H = 10


def make_runtime(sigma: bool, patch: bool, seed: int = 0) -> rt.PolicyRuntime:
    torch.manual_seed(seed)
    pi = Policy(PROPRIO_DIM, rt.policy_input_dim(8, sigma, patch), hist=H)
    qh = QueryHead(PROPRIO_DIM, H, 8, map_dim=MAP_GRID.shape[0], extra=1)
    for m in (pi, qh):  # running normalizers away from identity
        for name, b in m.named_buffers():
            if "mean" in name:
                b.normal_(0, 0.1)
    return rt.PolicyRuntime(pi, qh, sigma=sigma, patch=patch).eval()


def inputs(B: int = 6, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    mp = torch.stack(
        (torch.rand(B, generator=g), torch.rand(B, generator=g), torch.rand(B, generator=g) * 6 - 3, torch.zeros(B)), -1
    )
    pose = torch.cat((mp[:, :2], mp[:, 2:3] + 0.2, mp[:, 3:4] + 0.75), -1)
    return (
        torch.randn(B, H, PROPRIO_DIM, generator=g) * 0.3,
        torch.tensor([[0.5, 0.0, 0.1]]).expand(B, 3),
        torch.rand(B, CX, CY, generator=g) * 0.1,
        torch.rand(B, 4, CX, CY, generator=g),
        mp,
        pose,
        torch.rand(B, CX, CY, generator=g) * 0.05,
        torch.arange(B).float(),
    )


@pytest.mark.parametrize("sigma", (False, True))
@pytest.mark.parametrize("patch", (False, True))
def test_input_layout_is_training(sigma, patch):
    assert rt.policy_input_dim(8, sigma, patch) == goal_dim(8, sigma, patch)
    assert rt.touchdown_patch_dim(sigma) == patch_dim(sigma)
    obs, cmd, mu, S, mp, pose, sig, age = inputs()
    r = make_runtime(sigma, patch)
    with torch.no_grad():
        a, q = r(obs, cmd, mu, S, mp, pose, sig if sigma else None, age)
    assert a.shape == (6, 29) and q.shape == (6, 8, 2) and torch.isfinite(a).all()


@pytest.mark.parametrize("name", ("policy_sole", "policy_sole_g1", "policy_heights_only"))
def test_released_policies_supported(name):
    p = os.path.join(REPO, "data", "models", f"{name}.pt")
    if not os.path.exists(p):
        pytest.skip(f"{p} not here")
    assert rt.runtime_unsupported(torch.load(p, map_location="cpu", weights_only=False)) == []


def test_affordance_read_only_by_the_patch():
    obs, cmd, mu, S, mp, pose, sig, age = inputs()
    S2 = torch.rand_like(S)
    with torch.no_grad():
        no_patch = make_runtime(True, False)
        assert torch.equal(
            no_patch(obs, cmd, mu, S, mp, pose, sig, age)[0], no_patch(obs, cmd, mu, S2, mp, pose, sig, age)[0]
        )
        with_patch = make_runtime(True, True)
        assert not torch.equal(
            with_patch(obs, cmd, mu, S, mp, pose, sig, age)[0], with_patch(obs, cmd, mu, S2, mp, pose, sig, age)[0]
        )


def test_patch_picks_on_uniform_ground():
    """Uniformly holding ground (A = 1 everywhere): the first pick is the touchdown itself, then the nearest candidates
    10 cm away, the first index among ties (-0.1, 0) and then (0, -0.1), the ones within PATCH_SEP of a pick skipped."""
    r = make_runtime(False, True)
    B = 3
    mp = torch.zeros(B, 4)
    pose = torch.tensor([[0.0, 0.0, 0.0, 0.75]]).expand(B, 4)
    q2 = torch.tensor([[0.3, 0.1], [0.5, -0.1]]).expand(B, 2, 2)
    p = r.touchdown_patches(torch.zeros(B, CX, CY), torch.ones(B, 4, CX, CY), None, mp, pose, q2).view(B, 2, -1)
    picks = p[..., 50:].reshape(B, 2, 3, 3)
    want = torch.tensor([[0.0, 0.0, 1.0], [-0.1 / 0.15, 0.0, 1.0], [0.0, -0.1 / 0.15, 1.0]])
    assert torch.allclose(picks, want.expand_as(picks), atol=1e-6)
    assert torch.allclose(p[..., :25], torch.zeros(1)), "heights at stance level"
    assert torch.allclose(p[..., 25:50], torch.ones(1)), "2 A - 1"


def test_policy_onnx_matches_torch(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    r = make_runtime(True, True)
    obs, cmd, mu, S, mp, pose, sig, age = inputs(B=1)
    path = str(tmp_path / "policy.onnx")
    export_onnx(
        PolicyGraph(r, True),
        (obs, cmd, mu, S, mp, pose, sig, age),
        ["obs_hist", "cmd_obs", "mu", "S", "map_pose", "pose", "sig", "age"],
        ["action", "qloc"],
        path,
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    for seed in range(5):
        x = inputs(B=1, seed=seed)
        a, q = s.run(
            None,
            {k: v.numpy() for k, v in zip(("obs_hist", "cmd_obs", "mu", "S", "map_pose", "pose", "sig", "age"), x)},
        )
        with torch.no_grad():
            at, qt = r(*x[:6], x[6], x[7])
        assert np.abs(a - at.numpy()).max() < 1e-4 and np.abs(q - qt.numpy()).max() < 1e-5


def test_sigma_map_is_quantize_sigma():
    lv = torch.randn(3, CX, CY, generator=torch.Generator().manual_seed(1)) * 2 - 6
    assert torch.allclose(rt.SigmaMap()(lv), quantize_sigma(lv)[1], atol=1e-6)


def test_numpy_helpers_match_torch():
    """The robot's numpy mount and voxels (onrobot.runtime) against the torch modules the encoder graph was exported
    with."""
    g = torch.Generator().manual_seed(2)
    R = rot_rpy(torch.tensor([0.05]), torch.tensor([-0.08]), torch.tensor([0.3]))
    pts = torch.rand(1, 3000, 3, generator=g) * 4 - 2
    for pos_rpy, name in ((rt.LIDAR_MOUNT, "lidar"), (rt.DEPTH_MOUNT, "depth")):
        mount = Mount(WAIST, pos_rpy[0], pos_rpy[1])
        a = mount.to_pelvis(pts[0].numpy(), R[0].numpy())
        b = rt.sensor_to_pelvis(pts, R, pos_rpy)[0].numpy()
        assert np.abs(a - b).max() < 1e-5, name
    meta = {
        "grid": {
            "nx": NX,
            "ny": NY,
            "nz": 40,
            "cell": CELL,
            "x0": GRID_X0,
            "y0": GRID_Y0,
            "h_clamp": list(H_CLAMP),
            "dz": 0.05,
        },
        "nominal_pelvis": NOMINAL_PELVIS,
    }
    p = torch.cat((torch.rand(1, 5000, 2, generator=g) * 4 - 1.5, torch.rand(1, 5000, 1, generator=g) * 1.2 - 1.2), -1)
    ok = torch.rand(1, 5000, generator=g) > 0.1
    e_t = rt.voxel_counts(p, ok, 40, 0.05)[0].numpy()
    e_n = voxelize(p[0].numpy(), ok[0].numpy(), meta)[0]
    assert np.abs(e_t - e_n).max() < 1e-5 and e_n.sum() > 0
    assert math.isclose(float(np.expm1(e_n).sum()), float(np.expm1(e_t).sum()), rel_tol=1e-5)
