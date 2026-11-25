"""Label model: shapes, input handling, loading the released file, the nominal-touchdown helpers."""

import math
import os

import pytest
import torch

from sole.affordance import label_model as lm

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RELEASED = [os.path.join(REPO, "data", "models", "label_model.pt")]


@pytest.fixture
def released_path():
    for p in RELEASED:
        if os.path.exists(p):
            return p
    pytest.skip("released label model not in data/")


@pytest.fixture
def model():
    torch.manual_seed(0)
    return lm.LabelModel().eval()


def _inputs(n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    patch = (torch.rand(n, lm.PATCH_N, generator=g) * 2 - 1) * 0.8
    lo, hi = torch.tensor(lm.COND_LO), torch.tensor(lm.COND_HI)
    cond = lo + (hi - lo) * torch.rand(n, lm.COND_DIM, generator=g)
    return patch, cond


def test_patch_grid():
    assert lm.PATCH.shape == (28, 2) and lm.PATCH_SHAPE == (7, 4)
    assert torch.allclose(lm.PATCH[:, 0].unique(), torch.linspace(-0.12, 0.12, 7))
    # along * 4 + across: the across coordinate changes fastest
    assert torch.equal(lm.PATCH.reshape(7, 4, 2)[0, :, 1], torch.tensor([-0.06, -0.02, 0.02, 0.06]))


def test_model_size(model):
    assert sum(p.numel() for p in model.parameters()) == 29313
    assert set(model.state_dict()) == {"scale", "shift", "marginal", "patch_clamp"} | {
        f"net.{i}.{w}" for i in (0, 2, 4, 6) for w in ("weight", "bias")
    }


def test_patch_clamp(model):
    patch, cond = _inputs(64)
    big = patch.clone()
    big[:, 3] = 5.0
    capped = patch.clone()
    capped[:, 3] = 0.5
    assert torch.equal(model(big, cond), model(capped, cond))


def test_marginal_friction(model):
    patch, cond = _inputs(64)
    other = cond.clone()
    other[:, 5] = 1.1
    assert not torch.equal(model(patch, cond), model(patch, other))
    model.marginal_mu = True
    assert torch.equal(model(patch, cond), model(patch, other))


def test_patch_xy_rotates_with_yaw():
    xy = torch.tensor([[1.0, 2.0]])
    assert torch.allclose(lm.patch_xy(xy, torch.zeros(1))[0], xy + lm.PATCH)
    p = lm.patch_xy(xy, torch.full((1,), math.pi / 2))[0] - xy
    assert torch.allclose(p, torch.stack((-lm.PATCH[:, 1], lm.PATCH[:, 0]), -1), atol=1e-6)


def test_nominal_affordance_matches_model(model):
    def heights(q):
        return 0.1 * torch.sin(3 * q[..., 0]) + (q[..., 1] > 0.3).float() * 0.2

    xy = torch.rand(5, 3, 2)
    yaw = torch.rand(5, 3) * 6
    z = torch.zeros(5, 3)
    f = lm.patch_features(heights, xy, yaw, z)
    want = model.prob(f, lm.nominal_cond(f.shape[:-1], "cpu"))
    assert torch.equal(lm.nominal_affordance(model, heights, xy, yaw, z), want)


def test_load_released_file(released_path):
    m = lm.load_label_model(released_path, "cpu")
    assert m.marginal_mu and bool(m.marginal) and float(m.patch_clamp) == 0.5
    assert not any(p.requires_grad for p in m.parameters())
    assert lm.marginal_mu_of(released_path) is True
    # a policy checkpoint stores the state dict: loading it back gives the same model
    m2 = lm.load_label_model(m.state_dict(), "cpu")
    patch, cond = _inputs(256)
    assert torch.equal(m(patch, cond), m2(patch, cond))
    # flat ground at the stance level holds; a 0.4 m hole under the whole sole does not
    flat = lm.nominal_affordance(
        m, lambda q: torch.zeros(q.shape[:-1]), torch.zeros(1, 2), torch.zeros(1), torch.zeros(1)
    )
    hole = lm.nominal_affordance(
        m, lambda q: torch.full(q.shape[:-1], -0.4), torch.zeros(1, 2), torch.zeros(1), torch.zeros(1)
    )
    assert flat.item() > 0.9 and hole.item() < 0.1
