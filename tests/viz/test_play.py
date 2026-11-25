"""Tests of the policy viewer (scripts/play.py): its numpy helpers on CPU, and on a GPU a recorded take of each released
policy (states, lookups on the encoder map, the dynamics model's predictions) and the viser server coming up."""

from __future__ import annotations

import importlib.util
import os
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest
import torch

from sole.viz import studio_look as L
from sole.viz.take import crop_cells, crop_coords, heading, map_points, prediction_error, touchdowns

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.path.join(REPO, "data", "models")
POLICIES = ("policy_sole.pt", "policy_sole_g1.pt", "policy_heights_only.pt")
CROP = (-0.6, 2.0, -1.0, 1.0)
gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and importlib.util.find_spec("isaaclab") and os.path.isdir(MODELS)),
    reason="needs a GPU, Isaac Lab and the released models in data/models",
)


# ------------------------------------------------------------------------------------------------ numpy helpers
def test_touchdowns():
    con = np.zeros((10, 2))
    con[0] = 1.0  # standing at the start: not a touchdown
    con[3:6, 0] = 1.0
    con[5:, 1] = 0.9
    con[8:, 0] = 0.6
    assert touchdowns(con, 9, 5).tolist() == [[3, 0], [5, 1], [8, 0]]
    assert touchdowns(con, 9, 2).tolist() == [[5, 1], [8, 0]]
    assert touchdowns(con, 4, 5).tolist() == [[3, 0]]
    assert touchdowns(con, 9, 0).shape == (0, 2)


def test_map_points_round_trip():
    z = np.arange(65 * 50, dtype=float).reshape(65, 50) * 1e-3
    pose = np.array([3.0, -2.0, 0.7, 0.1])
    pts = map_points(z, pose, CROP)
    assert pts.shape == (65 * 50, 3) and np.array_equal(pts[:, 2], z.reshape(-1))
    # back into the crop: the cell centres, cell (0, 0) at the back right corner
    uv = crop_coords(pts[:, :2], pose, CROP).reshape(65, 50, 2)
    assert np.abs(uv).max() < 1.0
    assert np.allclose(uv[0, 0], [-1 + 1 / 65, -1 + 1 / 50]) and np.allclose(uv[-1, -1], [1 - 1 / 65, 1 - 1 / 50])
    g = crop_cells((65, 50), CROP)
    assert np.allclose(g[0, 0], [-0.6 + 0.02, -1.0 + 0.02]) and np.allclose(g[1, 0] - g[0, 0], [0.04, 0.0])


def test_crop_coords_broadcast():
    pose = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, np.pi / 2, 0.0]])  # (2, 4)
    xy = np.array([[[0.7, 0.0], [2.0, 1.0]], [[1.0, 1.7], [0.0, 1.0]]])  # (2, 2, 2): two points per map
    uv = crop_coords(xy, pose[:, None], CROP)
    assert np.allclose(uv[0, 0], [0.0, 0.0]) and np.allclose(uv[1, 0], [0.0, 0.0])  # 0.7 m ahead, centred
    assert np.allclose(uv[0, 1], [1.0, 1.0]) and np.allclose(uv[1, 1], [-1.0 + 1.2 / 2.6, 1.0])  # 1 m left


def test_heading():
    yaw = np.array([0.0, 0.5, -2.0, 3.0])
    q = np.stack((np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)), -1)
    assert np.allclose(heading(q), yaw)


def test_prediction_error():
    T, H = 40, 8
    pel = np.zeros((T, 3))
    pel[:, 0] = np.arange(T) * 0.01
    d_t = np.arange(0, T, 5)
    d_pel = np.stack([pel[t0 : t0 + H + 1] if t0 + H < T else np.zeros((H + 1, 3)) for t0 in d_t])
    d_pel[:, :, 1] += np.linspace(0, 0.1, H + 1)  # drifting sideways 0.1 m over the horizon
    med, p90 = prediction_error(pel, d_t, d_pel)
    assert med.shape == (H,) and np.allclose(med, np.linspace(0, 0.1, H + 1)[1:]) and np.allclose(p90, med)
    assert prediction_error(pel[:5], d_t[:1], d_pel[:1]) is None


def test_colours():
    a = L.affordance_rgb(np.array([0.0, 0.55, 1.0]))
    assert a.dtype == np.uint8 and a[0, 0] > a[0, 2] and a[2, 1] > a[2, 0]  # red low, teal high
    assert L.hexrgb((255, 0, 16)) == "#ff0010"
    assert L.height_rgb(np.array([-0.5, 0.5])).shape == (2, 3)
    assert L.horizon_rgb(np.linspace(0, 1, 5)).shape == (5, 3)
    assert L.gradient_css(L.AFFORDANCE).startswith("linear-gradient(90deg,#8e1f2f")


def test_terrain_patch():
    h = np.zeros((200, 300))
    h[:, 150:] = 0.3  # a step at x = 3.75 m
    mesh = L.terrain_patch(h, (0.0, 0.0, 0.025, 0.025), 3.75, 2.5, 0.0, 1.0)  # 2 m square, every 2nd sample
    assert 40**2 <= len(mesh.vertices) <= 42**2 and np.isclose(mesh.vertices[:, 2].max(), 0.3)
    assert mesh.visual.vertex_colors.shape == (len(mesh.vertices), 4)
    assert np.abs(mesh.vertices[:, :2] - [3.75, 2.5]).max() <= 1.0 + 0.025


# ------------------------------------------------------------------------------------------------ on a GPU
def _play(*argv: str, **kw) -> subprocess.Popen:
    cmd = [sys.executable, os.path.join(REPO, "scripts", "play.py"), *argv]
    return subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)


@gpu
@pytest.mark.parametrize("policy", POLICIES)
def test_recorded_take(policy, tmp_path):
    out = tmp_path / "take.npz"
    p = _play(os.path.join(MODELS, policy), "--kinds", "flat,stones", "--seconds", "2", "--record_only", str(out))
    log, _ = p.communicate(timeout=1800)
    assert p.returncode == 0, log[-4000:]
    tk = dict(np.load(out))
    T, N, K, HZ = 100, 2, 8, 32
    assert list(tk["kinds"]) == ["flat", "stones"] and int(tk["level"]) == 5
    assert tk["qpos"].shape == (T, N, 36) and np.isfinite(tk["qpos"]).all() and np.isfinite(tk["fcen"]).all()
    assert np.allclose(np.linalg.norm(tk["qpos"][..., 3:7], axis=-1), 1.0, atol=1e-4)
    # the robot on flat ground walks and does not fall
    assert not tk["fell"][:, 0].any()
    assert np.linalg.norm(tk["qpos"][-1, 0, :2] - tk["qpos"][0, 0, :2]) > 0.3
    # every step reads a map of its own robot, and the lookups land on that map's crop
    m = tk["map_idx"]
    assert (
        m.shape == (T, N)
        and (tk["map_robot"][m] == np.arange(N)).all()
        and (tk["map_t"][m] <= np.arange(T)[:, None]).all()
    )
    assert tk["look"].shape == (T, N, K, 3) and np.isfinite(tk["look"]).all()
    uv = crop_coords(tk["look"][..., :2], tk["map_pose"][m][:, :, None], tk["crop"])
    assert np.abs(uv).max() <= 1.0 + 1e-3
    assert np.isfinite(tk["map_z"].astype(np.float32)).all()
    # the lookups' heights lie on their map
    assert np.abs(tk["look"][..., 2] - tk["map_pose"][m][..., None, 3]).max() <= 1.0 + 1e-3
    assert bool(tk["reads_affordance"]) == (policy != "policy_heights_only.pt")
    if tk["reads_affordance"]:
        assert tk["look_a"].shape == (T, N, K) and (tk["look_a"] >= 0).all() and (tk["look_a"] <= 1).all()
        assert tk["map_a"].shape == tk["map_z"].shape
        assert tk["look_a"][:, 0].mean() > 0.5  # flat ground affords footholds everywhere
    else:
        assert "look_a" not in tk and "map_a" not in tk
    # a prediction every 0.1 s over the training horizon, starting from the take's own state
    D = T // 5
    assert (tk["d_t"] == np.arange(D) * 5).all()
    assert tk["d_pel"].shape == (D, N, HZ + 1, 3) and tk["d_qpos"].shape == (D, N, HZ + 1, 36)
    assert tk["d_feet"].shape == (D, N, HZ + 1, 2, 3)
    assert np.isfinite(tk["d_qpos"]).all() and np.isfinite(tk["d_feet"]).all()
    assert np.allclose(tk["d_qpos"][:, :, 0], tk["qpos"][tk["d_t"]], atol=1e-5)
    assert ((tk["d_alive"] >= 0) & (tk["d_alive"] <= 1)).all()
    med, _ = prediction_error(tk["qpos"][:, 0, :3], tk["d_t"], tk["d_pel"][:, 0])
    assert med[-1] < 0.3, med  # on flat ground the dynamics model stays within 30 cm over 0.64 s
    # the latest scans' returns
    assert tk["scan_lidar"].shape[0] == tk["scan_t"].shape[0] and np.isfinite(tk["scan_lidar"]).any()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@gpu
def test_viewer_serves():
    port = _free_port()
    p = _play(os.path.join(MODELS, POLICIES[0]), "--kinds", "flat,stones", "--seconds", "1", "--port", str(port))
    lines = []
    try:
        t_end = time.time() + 1800
        while time.time() < t_end:
            line = p.stdout.readline()
            if not line:
                break
            lines.append(line)
            if line.startswith("viewer ready"):
                break
        assert lines and lines[-1].startswith("viewer ready"), "".join(lines[-80:])
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=30) as r:
            assert r.status == 200 and b"<html" in r.read().lower()
        time.sleep(8)  # the playback loop keeps running
        assert p.poll() is None, p.stdout.read()[-4000:]
    finally:
        p.kill()
        p.wait()
