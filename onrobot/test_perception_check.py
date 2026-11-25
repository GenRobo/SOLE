"""The encoder check's parts without devices (onrobot/perception_check.py): the sweep tap, LiDAR-only sweeps and the
viewer stream's messages. Run: python -m pytest onrobot/test_perception_check.py (or python
onrobot/test_perception_check.py)."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from onrobot.perception_check import Streamer, pack, recv_frame, unpack
from onrobot.robot_loop import PoseHistory, SweepPerception
from onrobot.test_robot_loop import I3, META, MJCF, REPO, FakeController, FakePerception, floor, perception, sweep


def test_tap_sees_the_sweep():
    """Each published sweep reaches the tap with the encoder's inputs, the map and the depth frame it used."""
    sp, perc, ctrl = perception(9.8, 10.0, 10.0)
    got = []
    sp.tap = got.append
    assert sp.step(sweep(floor(0.79), 9.9, 10.0), 10.01) == ""
    f = got[0]
    assert f["lidar"].shape == (4000, 3) and f["lidar_ok"].all() and f["lidar_ok_raw"].all()
    assert f["depth"].shape == (64 * 40, 3) and f["depth_frame"][1] == 10.0 and f["t_end"] == 10.0
    assert np.allclose(f["mu"], 0.0) and f["S"].shape == (4, 2, 2) and f["t_encode"] >= 0.0
    print(f"tap ok: {len(f['lidar'])} LiDAR points, {len(f['depth'])} depth rays, encode {1000 * f['t_encode']:.2f} ms")


def test_lidar_only_sweep():
    """Without a depth camera (a check only: the encoder trained with it) the sweep is encoded from the LiDAR alone."""
    hist = PoseHistory()
    for t in np.arange(9.8, 10.03, 0.02):
        hist.add(float(t), np.zeros(4), I3, 0.0, None)
    perc, ctrl = FakePerception(), FakeController()
    sp = SweepPerception(META, perc, ctrl, threading.Lock(), hist, None, None, None)
    got = []
    sp.tap = got.append
    assert sp.step(sweep(floor(0.79), 9.9, 10.0), 10.01) == ""
    lp, ok, dp, dok, R, turn = perc.calls[0]
    assert dp is None and dok is None and ok.all() and len(ctrl.maps) == 1
    assert got[0]["depth"] is None and got[0]["depth_frame"] is None
    print("LiDAR-only sweep ok")


def test_stray_stamps_skipped():
    """A sweep whose points span far more than a sweep (stray time stamps) is skipped, not de-skewed on a huge grid."""
    sp, perc, ctrl = perception(9.8, 10.0, 10.0)
    raw, ok, ts = sweep(floor(0.79), 9.9, 10.0)
    ts = ts.copy()
    ts[0] = 0.0  # one point on another time base: the grid would hold 10 million steps
    why = sp.step((raw, ok, ts), 10.01)
    assert "span" in why and not perc.calls, why
    print(f"stray stamps ok: {why}")


def test_harness_filter():
    """With a harness zone, returns high beside the robot (the straps) are dropped and the floor is kept."""
    sp, perc, ctrl = perception(9.8, 10.0, 10.0)
    sp.harness = (0.7, 0.8)
    straps = np.stack((np.full(200, 0.15), np.linspace(-0.2, 0.2, 200), np.full(200, 0.45)), -1)  # 1.2 m up
    ground = floor(0.79)
    assert sp.step(sweep(np.concatenate((ground, straps)), 9.9, 10.0), 10.01) == ""
    ok = perc.calls[0][1]
    assert ok[: len(ground)].all() and not ok[len(ground) :].any()
    print(f"harness filter ok: {len(straps)} strap returns dropped, {len(ground)} floor returns kept")


def test_shadow_policy():
    """The shadow policy steps the controller on the published map, reports its targets against the joint limits, holds
    the previous action at 0 (the bridge's STAND) and never needs a bridge."""
    import json

    from onrobot.perception_check import MapSink, Shadow
    from onrobot.runtime import Controller

    bundle = os.environ.get("SOLE_BUNDLE", os.path.join(REPO, "deploy", "sole_g1"))
    if not os.path.exists(os.path.join(bundle, "meta.json")) or not os.path.exists(MJCF):
        raise unittest.SkipTest("no bundle / MJCF")
    meta = json.load(open(os.path.join(bundle, "meta.json")))

    class FakeBundle:  # the policy graph: a fixed action and lookups
        def __init__(self):
            self.meta = meta

        def policy(self, obs_hist, cmd_obs, mu, S, map_pose, pose, age, sig=None):
            return np.full((1, 29), 0.1, np.float32), np.tile(np.array([[0.3, 0.1]], np.float32), (1, 8, 1))

    ctrl = Controller(FakeBundle())
    sink, sh = MapSink(ctrl), Shadow(meta, MJCF)
    sig = np.full((65, 50), 0.02) if meta.get("sigma") else None  # a bundle whose policy reads the heights' sigma
    sink.publish(np.zeros((65, 50)), np.ones((4, 65, 50)), np.array([0.0, 0.0, 0.3, 0.75]), time.monotonic(), sig)
    st = {"q": np.array(meta["default_q"]), "dq": np.zeros(29), "gyro": np.zeros(3)}
    for _ in range(3):
        sh.step(ctrl, st, np.array([0, 0, -1], np.float32), 0.3, 0.0, meta)
    d = sh.summary()
    assert d["steps"] == 3 and d["finite"] and d["state"] == "ok" and abs(d["act_max"] - 0.1) < 1e-6, d
    assert np.all(ctrl.a_prev == 0.0) and d["margin_min"] > 0, d
    assert sh.last["qloc"].shape == (8, 2)
    print(f"shadow ok: {sh.summary_text()}")


def test_stream_roundtrip():
    """A frame survives pack -> socket -> unpack, arrays and info alike; a viewer gets heartbeats while nothing comes
    and then what the server pushes."""
    frame = {
        "lidar": np.random.default_rng(0).normal(size=(20000, 3)).astype(np.float32),
        "lidar_flag": np.ones(20000, np.uint8),
        "mu": np.zeros((65, 50), np.float32),
        "S": np.ones((4, 65, 50), np.float32),
        "depth": None,
        "info": {"t_end": 1.5, "ground_ok": True, "ground_why": "floor 0.79 m below the pelvis"},
    }
    back = unpack(pack(frame)[4:])
    assert set(back) == {"lidar", "lidar_flag", "mu", "S", "info"} and back["info"] == frame["info"]
    assert np.array_equal(back["lidar"], frame["lidar"]) and back["S"].shape == (4, 65, 50)
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.close()
    st = Streamer(port)
    c = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    for _ in range(50):  # until the server has registered the viewer
        if st.clients:
            break
        threading.Event().wait(0.02)
    assert recv_frame(c) == b"", "an idle stream sends heartbeats"
    st.push(frame)
    got = unpack(recv_frame(c))
    c.close()
    assert np.array_equal(got["lidar"], frame["lidar"]) and got["info"]["t_end"] == 1.5
    print(f"stream ok: {len(pack(frame)) / 1e6:.2f} MB per frame")


if __name__ == "__main__":
    for fn in (
        test_tap_sees_the_sweep,
        test_lidar_only_sweep,
        test_stray_stamps_skipped,
        test_harness_filter,
        test_shadow_policy,
        test_stream_roundtrip,
    ):
        fn()
