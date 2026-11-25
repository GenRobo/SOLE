"""scripts/train_label_model.py: data loading, AUROC and a short fit on drops whose label follows the terrain."""

import importlib.util
import os

import numpy as np
import pytest
import torch

from sole.affordance.label_model import COND_DIM, LABELS, PATCH_N

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="module")
def tlm():
    spec = importlib.util.spec_from_file_location(
        "train_label_model", os.path.join(REPO, "scripts", "train_label_model.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _drops(path: str, n: int, seed: int, kinds: list[str]):
    """Drops where a foot holds when the ground under the sole's back half is above the stance ground."""
    rng = np.random.default_rng(seed)
    patch = rng.uniform(-0.3, 0.3, (n, PATCH_N)).astype(np.float32)
    label = np.where(patch[:, :8].mean(1) > 0, 0, LABELS.index("unsupported"))
    np.savez(path, patch=patch, cond=rng.uniform(0, 1, (n, COND_DIM)).astype(np.float32), label=label,
             kind=rng.integers(0, len(kinds), n), kind_names=np.array(kinds))  # fmt: skip


def test_default_recipe(tlm):
    files = tlm.TRAIN_DATA.split(",")
    assert (
        len(files) == 16
        and files[0] == "data/drops/realistic_s1000.npz"
        and files[-1] == "data/drops/complex_s1007.npz"
    )
    assert tlm.VAL_DATA == "data/drops/realistic_s2000.npz,data/drops/complex_s2000.npz"


def test_auroc(tlm):
    score = torch.tensor([0.1, 0.4, 0.35, 0.8])
    pos = torch.tensor([False, False, True, True])
    assert tlm.auroc(score, pos) == pytest.approx(0.75)
    assert np.isnan(tlm.auroc(score, torch.ones(4, dtype=torch.bool)))


def test_load_remaps_kinds(tlm, tmp_path):
    a, b = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    _drops(a, 10, 0, ["flat", "stairs"])
    _drops(b, 10, 1, ["beams", "flat"])
    names: list[str] = []
    d = tlm.load_drops(f"{a},{b}", names, "cpu")
    assert names == ["flat", "stairs", "beams"]
    kb = np.load(b)["kind"]
    assert torch.equal(d["kind"][10:], torch.tensor(np.array([2, 0])[kb]))


def test_jitter_shifts_and_clamps(tlm):
    patch = torch.tensor([[0.0, 0.48, -0.3]])
    out = tlm.jitter(patch, torch.tensor([[-0.05]]))
    assert torch.allclose(out, torch.tensor([[0.05, 0.5, -0.25]]))


def test_short_fit_learns(tlm, tmp_path):
    tr, va = str(tmp_path / "tr.npz"), str(tmp_path / "va.npz")
    _drops(tr, 4096, 0, ["flat"])
    _drops(va, 1024, 1, ["flat"])
    torch.manual_seed(0)
    names: list[str] = []
    model, res = tlm.fit(tlm.load_drops(tr, names, "cpu"), tlm.load_drops(va, names, "cpu"), names, epochs=3, batch=256,
                         lr=3e-3, zref_jitter=0.05, dev="cpu")  # fmt: skip
    assert res["auroc"] > 0.95 and "auroc_jittered" in res and "auroc_flat" in res
