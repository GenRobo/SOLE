"""Checks of the recorder (onrobot/recorder.py) with robot_loop's RecordTap on this machine, without devices: sweeps and
control steps through the sockets into a run's directory and back; the tap's cost to the policy process and that it
never waits (no recorder, a recorder that stops and comes back).

Usage: python -m pytest onrobot/test_recorder.py
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from onrobot.recorder import FIXED, OFF, read_steps
from onrobot.robot_loop import STEP_FIELDS, RecordTap, record_message

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 47391  # not the run's own (robot_loop.RECORD_PORT), nor the viewer's
K = (384.0, 384.0, 240.0, 135.0)


def fake_sweep(i: int, rng) -> dict:
    """What SweepPerception.tap hands over: a MID-360 sweep's size, a 480x270 depth frame, a 40x40 map."""
    t_end = 100.0 + 0.1 * i
    ok = rng.random(20000) > 0.1
    dok = rng.random(1536) > 0.2
    return {
        "lidar": rng.normal(size=(20000, 3)).astype(np.float32),
        "lidar_ok": ok,
        "lidar_ok_raw": ok | (rng.random(20000) > 0.9),
        "depth": rng.normal(size=(1536, 3)).astype(np.float32),
        "depth_ok": dok,
        "depth_ok_raw": dok,
        "depth_frame": (rng.random((270, 480)).astype(np.float32) * 3, t_end - 0.01),
        "R_rel": np.eye(3),
        "turn": 0.01,
        "psi": 0.1 * i,
        "pose": np.array([0.1 * i, 0.0, 0.1 * i, 0.8]),
        "mu": rng.random((40, 40)).astype(np.float32),
        "S": rng.random((4, 40, 40)).astype(np.float32),
        "t_end": t_end,
        "t_start": t_end - 0.1,
        "t_encode": 0.01,
        "t_now": t_end + 0.03,
    }


def fake_step(t: float, psi: float, stepped: bool) -> np.ndarray:
    row = np.full(FIXED + (24 if stepped else 0), 0.5)
    row[OFF["t"]], row[OFF["t_state"]], row[OFF["mode"]], row[OFF["status"]], row[OFF["psi"]] = t + 0.001, t, 2, 0, psi
    if not stepped:
        row[OFF["target"]] = row[OFF["action"]] = np.nan
    else:
        row[FIXED:] = np.arange(24)
    return row


def start(out: str) -> subprocess.Popen:
    p = subprocess.Popen(
        [
            sys.executable,
            os.path.join(REPO, "onrobot", "recorder.py"),
            "--out",
            out,
            "--port",
            str(PORT),
            "--view_port",
            "0",
            "--cpu",
            "-1",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    while "waiting for robot_loop" not in p.stdout.readline():
        assert p.poll() is None, "the recorder did not start"
    return p


def test_roundtrip_and_restart():
    rng = np.random.default_rng(0)
    out = tempfile.mkdtemp(prefix="rec_test_")
    tap = RecordTap(
        PORT, extra=lambda: {"bundle": "test", "depth_K": K, "ground_ok": True, "ground_why": "", "skipped": 0}
    )
    sweeps = [fake_sweep(i, rng) for i in range(12)]
    # no recorder yet: every sweep dropped, steps sent into nothing, never a wait
    t0 = time.perf_counter()
    for i in range(3):
        tap.sweep(sweeps[i])
        tap.step(fake_step(sweeps[i]["t_end"], sweeps[i]["psi"], True))
    assert time.perf_counter() - t0 < 0.01, "the tap waited with no recorder"
    time.sleep(0.3)
    assert tap.sent == 0 and tap.dropped == 3, (tap.sent, tap.dropped)
    rec = start(out)
    time.sleep(1.1)  # the sender tries again each second
    calls = []
    for i in range(3, 8):
        for k in range(5):  # five control steps a sweep; the one at the sweep's end stepped
            tap.step(fake_step(sweeps[i]["t_end"] - 0.02 * (4 - k), sweeps[i]["psi"] + 0.05, stepped=k == 4))
        # the recorder runs at idle priority: give its step thread time to take the steps before their sweep comes (on a
        # busy machine the sweep was otherwise matched with the sweep before's steps)
        time.sleep(0.05)
        t1 = time.perf_counter()
        tap.sweep(sweeps[i])
        calls.append(time.perf_counter() - t1)
        time.sleep(0.1)
    time.sleep(0.5)
    files = sorted(glob.glob(os.path.join(out, "*.npz")))
    assert tap.sent == 5 and len(files) == 5, (tap.sent, tap.dropped, len(files))
    f, s = np.load(files[2]), sweeps[5]
    assert (
        np.array_equal(f["lidar"], s["lidar"]) and np.array_equal(f["mu"], s["mu"]) and np.array_equal(f["S"], s["S"])
    )
    assert np.array_equal(f["lidar_flag"] == 1, s["lidar_ok"]) and np.allclose(f["pose"], s["pose"])
    assert (
        f["depth_img"].shape == (135, 240)
        and f["depth_img"].dtype == np.uint16
        and np.allclose(f["depth_K"], np.array(K) / 2)
    )
    assert np.allclose(f["depth_img"], np.round(s["depth_frame"][0][::2, ::2] * 1000), atol=1)
    info = json.loads(str(f["info"]))
    assert (
        info["bundle"] == "test"
        and info["mode"] == "POLICY"
        and info["status"] == "ok"
        and abs(info["t_end"] - s["t_end"]) < 1e-9
    )
    # the step's lookups turned by its heading past the sweep's (0.05 rad)
    q = np.arange(24, dtype=np.float32).reshape(-1, 2)
    c, sn = np.cos(0.05), np.sin(0.05)
    assert np.allclose(f["qloc"], q @ np.array([[c, -sn], [sn, c]]).T, atol=1e-5)
    meta = json.load(open(os.path.join(out, "meta.json")))
    assert meta["step_fixed"] == FIXED and [tuple(x) for x in meta["step_fields"]] == list(STEP_FIELDS)
    st = read_steps(out)
    assert len(st["t"]) == 25, len(st["t"])  # the 3 before the recorder went nowhere
    assert (
        np.isnan(st["target"][3]).all()
        and np.isnan(st["qloc"][3]).all()
        and np.array_equal(st["qloc"][4].ravel(), np.arange(24))
    )
    assert np.array_equal(st["mode"], np.full(25, 2.0)) and st["q"].shape == (25, 29)
    # the recorder stops: the tap drops, then picks the new one up
    rec.terminate()
    rec.wait()
    tap.sweep(sweeps[8])
    time.sleep(0.3)
    rec = start(out)
    time.sleep(1.1)
    for i in range(9, 12):
        tap.sweep(sweeps[i])
        time.sleep(0.15)
    time.sleep(0.5)
    rec.terminate()
    rec.wait()
    files = sorted(glob.glob(os.path.join(out, "*.npz")))
    assert len(files) >= 7 and files[-1].endswith(f"{len(files) - 1:06d}.npz"), [os.path.basename(x) for x in files]
    print(
        f"test_roundtrip_and_restart ok: {len(files)} sweeps written, tap.sweep() max {1e6 * max(calls):.0f} us, "
        f"sent {tap.sent} dropped {tap.dropped}"
    )


def test_sender_cost():
    """The sender thread's own Python work per sweep (header, views; the socket's copies run without the GIL)."""
    rng = np.random.default_rng(1)
    s = fake_sweep(0, rng)
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        head, arrays = record_message(s, {"bundle": "test", "depth_K": K})
        views = [v.reshape(-1).view(np.uint8) for v in arrays]
    us = 1e6 * (time.perf_counter() - t0) / n
    mb = (len(head) + sum(v.nbytes for v in views)) / 1e6
    assert us < 1000, us
    print(f"test_sender_cost ok: {us:.0f} us of Python per sweep for {mb:.2f} MB")


if __name__ == "__main__":
    test_sender_cost()
    test_roundtrip_and_restart()
