"""Checks of the policy process's parts without devices (onrobot/robot_loop.py): the odometry history interpolated
between control steps, the map's freshness tiers, sensors that stall or repeat themselves, a perception thread that
dies, the robot's own body dropped from its scans, and the LiDAR frame check.

Usage: python -m pytest onrobot/test_robot_loop.py   (the body checks need data/g1_description; skipped without it)
"""

from __future__ import annotations

import collections
import math
import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from onrobot.robot_loop import (
    AGE_MARGIN_S,
    DEPTH_MAX_LAG_S,
    LIDAR_SELF_RANGE,
    MAP_STOP_S,
    SENSOR_TIMEOUT_S,
    Freshness,
    LivoxSweeps,
    PoseHistory,
    RealSenseDepth,
    SweepPerception,
    ground_check,
    stick_command,
    warm_up,
)
from onrobot.runtime import Controller, Mount, cmd_obs, rot_rpy, rot_z, wrap
from onrobot.state import Kinematics, deskew, inside_boxes, relative_attitude, sensor_pose

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MJCF = os.path.join(REPO, "data", "g1_description", "g1_29dof.xml")
# what scripts/export_bundle.py writes (the training's waist and head sensor mounts), latency 1-3 steps
META = {
    "control_dt": 0.02,
    "perception_latency_trained_steps": [1, 3],
    "perception_period_steps": 5,
    "nominal_pelvis": 0.75,
    "waist": [-0.0039635, 0.0, 0.044],
    "lidar": {"pos": [-0.00368, 0.00003, 0.46018], "rpy": [math.pi, 0.04014, 0.0]},
    "depth": {
        "pos": [0.05366, 0.01753, 0.47387],
        "rpy": [0.0, 0.83078, 0.0],
        "fov_deg": [87.0, 58.0],
        "res": [64, 40],
        "range": [0.2, 4.0],
    },
}
# legs (hip pitch, roll, yaw, knee, ankle pitch, roll) x 2, waist, left and right arm
DEFAULT_Q = (
    [-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0] + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0]
)
LIDAR = Mount(META["waist"], META["lidar"]["pos"], META["lidar"]["rpy"])
I3 = np.eye(3, dtype=np.float32)
# the sole's heel and toe corners in the ankle roll link's frame
SOLE = np.array([(-0.05, 0.025, -0.03), (-0.05, -0.025, -0.03), (0.12, 0.03, -0.03), (0.12, -0.03, -0.03)])


class FakePerception:
    """The encoder: records what it was given (or fails)."""

    def __init__(self, fail: bool = False):
        self.calls, self.fail = [], fail

    def scan(self, lp, ok, dp, dok, R_rel, turn):
        if self.fail:
            raise RuntimeError("the encoder failed")
        self.calls.append((lp, ok, dp, dok, R_rel, turn))
        return np.zeros((2, 2)), np.zeros((4, 2, 2)), None  # runtime.Perception.scan: mu, S, sig (None: no meta sigma)


class FakeController:
    def __init__(self):
        self.maps = []

    def publish(self, mu, S, pose, t_scan, sig=None):
        self.maps.append((pose, t_scan))


class FakeDepth:
    K = (60.0, 60.0, 64.0, 40.0)

    def __init__(self, stamp: float | None):
        self.frame = None if stamp is None else (np.zeros((80, 128), np.float32), stamp)

    def near(self, t: float, t_max: float):
        return self.frame if self.frame is not None and self.frame[1] <= t_max else None


class FakeLidar:
    def __init__(self, sweeps):
        self.sweeps = list(sweeps)

    def get(self):
        return self.sweeps.pop(0) if self.sweeps else None


def to_sensor(mount: Mount, p: np.ndarray, R_rel: np.ndarray) -> np.ndarray:
    """Points in the pelvis's heading frame -> the raw sensor frame (Mount.to_pelvis inverted)."""
    o, Rs = mount.pose(R_rel)
    return ((p - o) @ Rs).astype(np.float32)


def floor(depth: float, n: int = 4000, seed: int = 0) -> np.ndarray:
    """Floor points 0.5-3 m around the pelvis, ``depth`` below it (heading frame)."""
    rng = np.random.default_rng(seed)
    r, a = rng.uniform(0.5, 3.0, n), rng.uniform(-math.pi, math.pi, n)
    return np.stack((r * np.cos(a), r * np.sin(a), np.full(n, -depth)), -1)


def sole_corners(kin: Kinematics) -> np.ndarray:
    """The sole corners of the last Kinematics call, relative to the pelvis (world axes): (2, 4, 3)."""
    feet = [kin.m.body(b).id for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    return np.stack([kin.d.xpos[b] + SOLE @ kin.d.xmat[b].reshape(3, 3).T for b in feet])


def kinematics() -> Kinematics:
    if not os.path.exists(MJCF):
        raise unittest.SkipTest(f"no {MJCF}")
    import mujoco

    m = mujoco.MjModel.from_xml_path(MJCF)
    # the hinge joints in the MJCF's order: Unitree's motor order
    names = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    return Kinematics(MJCF, names)


def perception(
    t0: float,
    t_end: float,
    depth_stamp: float | None,
    boxes=None,
    R_rel=I3,
    half=None,
    perc=None,
    lidar=None,
    depth=None,
):
    """A SweepPerception over a still robot's history from t0 to past t_end, fakes for the rest."""
    hist = PoseHistory()
    for t in np.arange(t0, t_end + 0.03, 0.02):
        hist.add(float(t), np.zeros(4), R_rel, 0.0, boxes)
    perc, ctrl = perc or FakePerception(), FakeController()
    depth = FakeDepth(depth_stamp) if depth is None else depth
    return SweepPerception(META, perc, ctrl, threading.Lock(), hist, lidar, depth, half), perc, ctrl


def realsense(keep: int = 40) -> RealSenseDepth:
    """A RealSenseDepth without a camera: frames go in through ``take``."""
    d = object.__new__(RealSenseDepth)
    d.lock, d.frames, d.K = threading.Lock(), collections.deque(maxlen=keep), FakeDepth.K
    d.t_rx, d.repeats, d.dropped, d.error = -math.inf, 0, 0, None
    return d


def livox() -> LivoxSweeps:
    """A LivoxSweeps without ROS: sweeps go in through ``take``."""
    lv = object.__new__(LivoxSweeps)
    lv.q, lv.t_rx, lv.t_last, lv.stale = collections.deque(maxlen=2), -math.inf, -math.inf, 0
    return lv


def sweep(p: np.ndarray, t0: float, t_end: float, R_rel=I3):
    raw = to_sensor(LIDAR, p, R_rel)
    return raw, np.ones(len(raw), bool), np.linspace(t0, t_end, len(raw))


def test_history_interpolates():
    """With steps at 1.000 and 1.020 s, a time of 1.001 s is 5 % of the way between them; times outside hold the ends,
    and a state seen again is not a new step."""
    h = PoseHistory()
    h.add(1.000, np.array([0.0, 0.0, 3.1, 0.7]), rot_z(0.0), 3.1)
    h.add(1.020, np.array([0.2, 0.0, -3.1, 0.8]), rot_z(0.2), -3.1)  # the heading turns 0.083 rad through pi
    h.add(1.020, np.array([9.0, 9.0, 0.0, 0.0]), rot_z(1.0), 0.0)
    tr = h.snapshot()
    assert len(tr) == 2, "the same state again is not added"
    assert tr.nearest([0.5, 1.001, 1.009, 1.011, 1.019, 2.0]).tolist() == [0, 0, 0, 1, 1, 1]
    pose, R, psi = tr.at(1.001)
    turn = 2 * math.pi - 6.2
    assert np.allclose(pose[[0, 1, 3]], [0.01, 0.0, 0.705]) and abs(wrap(pose[2] - 3.1 - 0.05 * turn)) < 1e-9
    assert np.allclose(R, rot_z(0.01), atol=1e-6) and abs(wrap(psi - 3.1 - 0.05 * turn)) < 1e-9
    assert np.allclose(tr.at(0.0)[0], [0.0, 0.0, 3.1, 0.7]) and np.allclose(tr.at(5.0)[0][[0, 1, 3]], [0.2, 0.0, 0.8])
    print("history ok: interpolated between steps, held at the ends")


def test_deskew_between_steps():
    """A point taken 1 ms after a step while the robot turns 0.1 rad per step: de-skewed from the interpolated sensor
    pose it lands where it is at the sweep's end; from the next step's pose it would be ~15 cm off."""
    h = PoseHistory()
    for t, y in ((1.000, 0.0), (1.020, 0.1)):
        h.add(t, np.array([0.0, 0.0, y, 0.0]), I3, y)
    tr = h.snapshot()
    world = np.array([1.5, 0.3, -0.7, 1.0])  # a point in the odometry frame
    T_at = sensor_pose(np.array([0.0, 0.0, 0.005, 0.0]), I3, LIDAR)  # the heading at 1.001 s
    T_end = sensor_pose(np.array([0.0, 0.0, 0.1, 0.0]), I3, LIDAR)
    seen = (np.linalg.inv(T_at) @ world)[None, :3].astype(np.float32)
    want = (np.linalg.inv(T_end) @ world)[:3]
    got = deskew(seen, np.arange(1), tr.sensor_poses([1.001, 1.020], LIDAR))[0]
    old = deskew(seen, np.zeros(1, np.int64), np.stack((T_end, T_end)))[0]  # the 1.020 s pose for the point
    assert np.abs(got - want).max() < 1e-5, got - want
    assert np.abs(old - want).max() > 0.1, "the next step's pose, for scale"
    print(
        f"de-skew ok: {1000 * np.abs(got - want).max():.3f} mm off (the next step's pose: "
        f"{1000 * np.abs(old - want).max():.0f} mm)"
    )


def test_sweep_deskew():
    """The perception thread de-skews a sweep taken while the robot turns 2 rad/s: every point lands where it is at the
    sweep's end within millimetres (the 1 ms grid)."""
    yaw = lambda t: 2.0 * (t - 9.8)  # noqa: E731
    hist = PoseHistory()
    for t in np.arange(9.8, 10.05, 0.02):
        hist.add(float(t), np.array([0.0, 0.0, yaw(t), 0.0]), I3, yaw(t))
    perc, ctrl = FakePerception(), FakeController()
    sp = SweepPerception(META, perc, ctrl, threading.Lock(), hist, None, FakeDepth(10.0), None)
    world = np.concatenate((floor(0.79, n=2000), np.ones((2000, 1))), -1)
    ts = np.linspace(9.9, 10.0, 2000)
    seen = np.stack(
        [(np.linalg.inv(sensor_pose(np.array([0.0, 0.0, yaw(t), 0.0]), I3, LIDAR)) @ w)[:3] for t, w in zip(ts, world)]
    )
    assert sp.step((seen.astype(np.float32), np.ones(2000, bool), ts), 10.01) == ""
    want = (world @ np.linalg.inv(sensor_pose(np.array([0.0, 0.0, yaw(10.0), 0.0]), I3, LIDAR)).T)[:, :3]
    err = np.linalg.norm(perc.calls[0][0] - want, axis=-1)
    assert err.max() < 0.005, err.max()
    print(f"sweep de-skew ok: turning 2 rad/s, largest error {1000 * err.max():.1f} mm")


def test_freshness():
    """Within the trained ages: on; past them: stand; past MAP_STOP_S (a 60 s old map too), no map, a silent sensor or a
    dead perception thread: no targets."""
    f = Freshness(META)
    assert f.age_steps == 7 and abs(f.max_age - (0.16 + AGE_MARGIN_S)) < 1e-9, (f.age_steps, f.max_age)
    now, rx = 100.0, {"LiDAR": 99.95, "depth camera": 99.99}
    assert f(now, now - 0.15, True, rx) == ("ok", "")
    assert f(now, now - f.max_age - 0.01, True, rx)[0] == "stand"
    assert f(now, now - MAP_STOP_S - 0.01, True, rx)[0] == "stop"
    assert f(now, now - 60.0, True, rx)[0] == "stop"
    assert f(now, None, True, rx) == ("stop", "no map yet")
    assert f(now, now - 0.05, False, rx) == ("stop", "the perception thread died")
    assert f(now, now - 0.05, True, {**rx, "depth camera": now - SENSOR_TIMEOUT_S - 0.01})[0] == "stop", (
        "a stalled camera"
    )
    assert f(now, now - 0.05, True, {**rx, "LiDAR": -math.inf})[0] == "stop", "no sweep yet"
    print(
        "freshness ok: ok within the trained ages, stand past them, stop past",
        MAP_STOP_S,
        "s or on a sensor / thread failure",
    )


def test_age_input_held():
    """The age input of a map older than any trained one is held at the oldest (standing on it), unless not asked to."""
    seen = []

    class B:
        meta = {
            "default_q": [0.0] * 29,
            "action_scale": [0.25] * 29,
            "kp": [1.0] * 29,
            "kd": [1.0] * 29,
            "hist": 2,
            "nominal_pelvis": 0.75,
            "no_reg": True,
            "control_dt": 0.02,
        }

        def policy(self, obs_hist, cmd_obs, mu, S, map_pose, pose, age, sig=None):
            seen.append(float(age[0]))
            return np.zeros((1, 29), np.float32), np.zeros((1, 4, 2), np.float32)

    c = Controller(B())
    c.publish(np.zeros((2, 2)), np.zeros((4, 2, 2)), np.zeros(4), 10.0)
    args = (
        np.zeros(29),
        np.zeros(29),
        np.zeros(3, np.float32),
        np.array([0.0, 0.0, -1.0], np.float32),
        np.zeros(3),
        0.0,
        10.3,
    )
    c.step(*args, age_max=7)
    c.step(*args)
    assert seen == [7.0, 15.0], seen
    print("age input ok: held at the trained 7 steps (15 unheld)")


def test_stalled_sensors():
    """A camera or LiDAR sending the same data again does not look alive (t_rx); a sweep whose depth frame is too old,
    or whose stamps run ahead of the clock, is skipped, not encoded."""
    d = realsense()
    d.take(np.zeros((2, 2), np.float32), 10.0)
    t_rx = d.t_rx
    time.sleep(0.002)
    d.take(np.ones((2, 2), np.float32), 10.0)
    assert d.t_rx == t_rx and d.repeats == 1 and len(d.frames) == 1 and d.frames[-1][0].sum() == 0, (
        "a repeated depth frame"
    )
    lv = livox()
    pts, ok, ts = sweep(floor(0.79), 9.9, 10.0)
    lv.take(pts, ok, ts)
    t_rx = lv.t_rx
    time.sleep(0.002)
    lv.take(pts, ok, ts)
    assert lv.t_rx == t_rx and lv.stale == 1 and len(lv.q) == 1, "a repeated sweep"
    sp, perc, ctrl = perception(9.8, 10.0, 10.0 - DEPTH_MAX_LAG_S - 0.05)
    assert "depth frame" in sp.step((pts, ok, ts), 10.01) and not perc.calls and not ctrl.maps, "an old depth frame"
    sp, perc, ctrl = perception(9.8, 10.0, None)
    assert sp.step((pts, ok, ts), 10.01) == "no depth frame" and not perc.calls
    sp, perc, ctrl = perception(9.8, 10.0, 10.0)
    assert "ahead" in sp.step((pts, ok, ts + 3.0), 10.01) and not perc.calls, "stamps on another clock"
    assert sp.step((pts, ok, ts), 10.01) == "" and len(ctrl.maps) == 1, "a fresh sweep is published"
    print("stalled sensors ok: repeats are no news, old depth frames and foreign stamps skip the sweep")


def test_stray_stamps_recover():
    """One stamp ahead of the clock (a LiDAR point, a depth frame) does not become the last one seen: the good sweeps
    and frames after it are taken (else the sensor would look silent until the clock caught up)."""
    now = time.monotonic()
    pts, ok, ts = sweep(floor(0.79), now - 0.2, now - 0.1)
    lv = livox()
    bad = ts.copy()
    bad[-1] = now + 1e6
    lv.take(pts, ok, bad)
    assert lv.t_rx == -math.inf and lv.t_last == -math.inf and len(lv.q) == 1, (
        "queued (the perception thread says why), no news"
    )
    lv.get()
    lv.take(pts, ok, ts + 0.1)
    assert lv.t_rx > now and len(lv.q) == 1 and lv.t_last == float(ts.max() + 0.1), "the next good sweep"
    d = realsense()
    d.take(np.zeros((2, 2), np.float32), now + 1e6)
    d.take(np.zeros((2, 2), np.float32), math.nan)
    assert d.dropped == 2 and not d.frames and d.t_rx == -math.inf, "future and NaN depth stamps dropped"
    d.take(np.zeros((2, 2), np.float32), now)
    assert len(d.frames) == 1 and d.t_rx > now, "the next good frame"
    print("stray stamps ok: a future LiDAR or depth stamp no longer blocks the sweeps and frames after it")


def test_depth_matching():
    """The depth frame is the kept one nearest the sweep's end that the state history reaches: none past the last
    control step (it would take a held pose), and a sweep that comes in late still finds its own."""
    d = realsense()
    for t in np.arange(9.5, 10.25, 1 / 60):  # 60 Hz frames up to 10.24
        d.take(np.zeros((80, 128), np.float32), float(t))
    pts, ok, ts = sweep(floor(0.79), 9.9, 10.0)
    sp, perc, ctrl = perception(9.0, 10.0, None, depth=d)  # odometry up to 10.02
    used = []
    sp.tap = lambda x: used.append(x["depth_frame"][1])
    assert sp.step((pts, ok, ts), 10.25) == "", "a sweep 0.25 s late: its own depth frame"
    assert abs(used[0] - 10.0) < 1 / 120 + 1e-9, used
    assert d.near(10.0, 10.0 - 0.004)[1] <= 10.0 - 0.004, "nothing past the odometry"
    late = realsense()
    late.take(np.zeros((80, 128), np.float32), 10.024)  # past the odometry (10.02) only
    sp, _, _ = perception(9.0, 10.0, None, depth=late)
    assert sp.step((pts, ok, ts), 10.03) == "no depth frame", "a frame past the odometry is not placed with a held pose"
    print(
        f"depth matching ok: a late sweep used the frame {1000 * (used[0] - 10.0):+.1f} ms from its end; none past the "
        "odometry"
    )


def test_warm_up_shapes():
    """warm_up feeds the graphs' shapes: S (1, 4, CX, CY), the age (1,), and the map's sigma (1, CX, CY) only to a
    bundle with meta sigma."""

    class FakeBundle:
        def __init__(self, sigma: bool):
            self.meta = {
                "grid": {"nx": 8, "ny": 8, "nz": 3},
                "map": {"cx": 6, "cy": 5, "s_yaws": [-45, 0, 45, 90]},
                "memory": {"ch": 2},
                "hist": 3,
                "no_reg": True,
                "sigma": sigma,
            }
            self.seen = []

        def perception(self, *a):
            pass

        def policy(self, obs_hist, cmd_obs, mu, S, map_pose, pose, age, sig=None):
            self.seen.append((S.shape, age.shape, None if sig is None else sig.shape))

    for sigma, sig_shape in ((False, None), (True, (1, 6, 5))):
        b = FakeBundle(sigma)
        warm_up(b, 2)
        assert b.seen == [((1, 4, 6, 5), (1,), sig_shape)] * 2, (sigma, b.seen)
    print("warm-up ok: S (1, 4, CX, CY), age (1,); sig (1, CX, CY) with meta sigma")


def test_sigma_reaches_the_policy():
    """A meta "sigma" bundle: Perception.scan returns perception.onnx's fifth output, the Controller publishes it with
    its map and feeds it to policy.onnx as "sig"; a map published without it is refused, and a bundle without sigma
    never passes one."""
    from onrobot.runtime import Bundle, Perception

    class Graph:
        def __init__(self, outs):
            self.outs, self.feeds = outs, []

        def run(self, _, feeds):
            self.feeds.append(feeds)
            return [o.copy() for o in self.outs]

    for sigma in (True, False):
        b = object.__new__(Bundle)
        b.meta = dict(
            META,
            hist=2,
            default_q=DEFAULT_Q,
            action_scale=[0.25] * 29,
            kp=[1.0] * 29,
            kd=[0.1] * 29,
            no_reg=True,
            sigma=sigma,
            grid={"nx": 4, "ny": 4, "nz": 2, "cell": 1.0, "x0": -2.0, "y0": -2.0, "h_clamp": [-1.0, 1.0], "dz": 1.0},
            memory={"ch": 3},
        )
        b.sigma = sigma
        sig_out = np.full((1, 6, 5), 0.03, np.float32)
        b.per = Graph(
            [
                np.zeros((1, 3, 4, 4), np.float32),
                np.zeros((1, 4), np.float32),
                np.zeros((1, 6, 5), np.float32),
                np.ones((1, 4, 6, 5), np.float32),
            ]
            + ([sig_out] if sigma else [])
        )
        b.pol = Graph([np.zeros((1, 29), np.float32), np.zeros((1, 8, 2), np.float32)])
        p = Perception(b)
        mu, S, sig = p.scan(np.zeros((3, 3), np.float32), np.ones(3, bool), None, None, I3, 0.0)
        assert (sig is not None) == sigma and (sig is None or np.array_equal(sig, sig_out[0])), sig
        c = Controller(b)
        if sigma:
            try:
                c.publish(mu, S, (0.0, 0.0, 0.0, 0.75), 0.0)
                raise AssertionError("a sigma bundle's map published without its sigma")
            except ValueError:
                pass
        c.publish(mu, S, (0.0, 0.0, 0.0, 0.75), 0.0, sig)
        c.step(
            np.array(DEFAULT_Q, np.float32),
            np.zeros(29, np.float32),
            np.zeros(3, np.float32),
            np.array([0, 0, -1.0], np.float32),
            np.zeros(3, np.float32),
            0.0,
        )
        f = b.pol.feeds[-1]
        assert ("sig" in f) == sigma and (not sigma or np.array_equal(f["sig"], sig_out)), sorted(f)
    print(
        "sigma ok: perception.onnx's sig -> Perception.scan -> Controller.publish -> policy.onnx's sig (and none "
        "without meta sigma)"
    )


def test_dead_perception_thread():
    """An exception in the perception thread ends it with its error set; the control loop sees it and stops the
    targets."""
    now = time.monotonic()
    sw = sweep(floor(0.79), now - 0.1, now - 0.01)
    sp, _, _ = perception(now - 0.2, now, now - 0.01, perc=FakePerception(fail=True), lidar=FakeLidar([sw]))
    hook, threading.excepthook = threading.excepthook, lambda args: None  # the traceback is expected
    try:
        th = threading.Thread(target=sp.run, daemon=True)
        th.start()
        th.join(2.0)
    finally:
        threading.excepthook = hook
    assert not th.is_alive() and "the encoder failed" in sp.error, sp.error
    alive = th.is_alive() and sp.error is None
    assert Freshness(META)(time.monotonic(), now - 0.01, alive, {})[0] == "stop"
    print("dead perception thread ok:", sp.error, "-> stop")


def link_surface(kin: Kinematics, link: str) -> np.ndarray:
    """The vertices of a link's mesh where the last Kinematics call put them (the pelvis's frame; heading 0 here)."""
    import mujoco

    m, d = kin.m, kin.d
    g = next(
        g
        for g in range(m.ngeom)
        if m.geom_bodyid[g] == m.body(link).id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
    )
    a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
    return d.geom_xpos[g] + m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T


def test_self_filter():
    """Points on the forearms, a thigh, a shin and a hand (their meshes' vertices, standing in the default pose) are the
    robot's own; the floor around and between the feet is not."""
    kin = kinematics()
    kin(np.array([1.0, 0.0, 0.0, 0.0]), np.array(DEFAULT_Q))
    soles = sole_corners(kin)
    c, R = kin.body_boxes()
    links = ("left_elbow_link", "right_elbow_link", "left_hip_yaw_link", "right_knee_link", "left_rubber_hand")
    body = np.concatenate([link_surface(kin, k) for k in links])
    z = float(soles[..., 2].min()) - 0.005  # the soles' spheres touch the floor
    ground = np.concatenate((floor(-z), [[0.3, 0.0, z], [0.0, 0.0, z], [-0.3, 0.0, z]]))  # around and between the feet
    assert inside_boxes(body, c, R, kin.box_half).all(), "body points"
    assert not inside_boxes(ground, c, R, kin.box_half).any(), "floor points"
    # returns a few cm off the shoulders and head (their meshes pushed 4.5 cm outwards) are the robot's too
    upper = [link_surface(kin, k) for k in ("left_shoulder_roll_link", "right_shoulder_roll_link", "head_link")]
    off = np.concatenate(
        [v + 0.045 * (v - v.mean(0)) / np.linalg.norm(v - v.mean(0), axis=-1, keepdims=True) for v in upper]
    )
    assert inside_boxes(off, c, R, kin.box_half).all(), "returns just off the shoulders and head"
    print(
        f"self-filter ok: {len(body)} mesh points of {', '.join(links)} and {len(off)} returns 4.5 cm off the "
        "shoulders "
        f"and head dropped, {len(ground)} floor points kept ({len(c)} link boxes)"
    )


def test_sweep_drops_body():
    """The perception thread drops LiDAR returns on the forearm (its boxes at the points' control steps) and keeps the
    floor, which also passes the frame check."""
    kin = kinematics()
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    R_p, R_t = kin(quat, np.array(DEFAULT_Q))
    soles = sole_corners(kin)
    R_rel = relative_attitude(R_p, R_t)
    c, R = kin.body_boxes()
    arm = link_surface(kin, "left_elbow_link")[::4]
    ground = floor(0.005 - float(soles[..., 2].min()))  # the floor the soles stand on
    sp, perc, ctrl = perception(9.8, 10.0, 10.0, boxes=(c, R), R_rel=R_rel, half=kin.box_half)
    # returns closer to the LiDAR than LIDAR_SELF_RANGE go even where no body box reaches (0.3 m above it)
    o = LIDAR.pose(R_rel)[0]
    near = o + np.array([[0.0, 0.0, 0.3], [0.05, 0.1, 0.28], [-0.05, -0.1, 0.28]])
    assert (
        not inside_boxes(near, c, R, kin.box_half).any()
        and (np.linalg.norm(near - o, axis=-1) < LIDAR_SELF_RANGE).all()
    )
    pts = np.concatenate((ground, arm, near))
    assert sp.step(sweep(pts, 9.9, 10.0, R_rel), 10.01) == ""
    ok = perc.calls[0][1]
    assert ok[: len(ground)].all() and not ok[len(ground) :].any(), (ok[: len(ground)].mean(), ok[len(ground) :].mean())
    assert sp.ground_ok, sp.ground_why
    print(
        f"sweep ok: {len(arm)} forearm returns and {len(near)} within {LIDAR_SELF_RANGE} m of the LiDAR dropped, "
        f"{len(ground)} floor returns kept; frame check: {sp.ground_why}"
    )


def test_ground_check():
    """A standing robot's floor passes; the same cloud already turned by the driver (roll 180, then meta's upside-down
    mount again) puts the floor above the robot and fails, as do a floor at the wrong depth or tilted."""
    p, ok = floor(0.79), np.ones(4000, bool)
    raw = to_sensor(LIDAR, p, I3)
    good, why = ground_check(LIDAR.to_pelvis(raw, I3), ok, 0.75)
    assert good, why
    turned = raw * np.array([1.0, -1.0, -1.0], np.float32)  # the driver's extrinsic roll 180
    bad, why2 = ground_check(LIDAR.to_pelvis(turned, I3), ok, 0.75)
    assert not bad and "turned twice" in why2, why2
    assert not ground_check(LIDAR.to_pelvis(to_sensor(LIDAR, floor(1.2), I3), I3), ok, 0.75)[0], "a floor 1.2 m down"
    tilted = p @ rot_rpy(0.3, 0.0, 0.0).T.astype(np.float64)
    assert not ground_check(tilted, ok, 0.75)[0], "a floor tilted 17 deg"
    print(f"ground check ok: {why}; turned twice: {why2.split(' (')[0]}")


def test_sticks_are_rates():
    """The remote's sticks are body-frame rates: the yaw input follows the right stick and is 0 the step it is let go
    (whatever was turned before), the speed follows the left stick forward only; nothing outside POLICY / 'ok'."""

    def yaw(sticks, psi=0.3):  # the command input the policy gets (vx_max 0.5, turn_rate 0.6, heading_gain 1)
        vx, target = stick_command(sticks, True, psi, 0.5, 0.6, 1.0)
        return cmd_obs(vx, 0.0, target, psi)

    for psi in (0.3, 3.1, -3.1):  # also where the target wraps past +-pi
        assert abs(yaw((0, 0, 1.0, 0), psi)[2] + 0.6) < 1e-6, "right: clockwise"
        assert abs(yaw((0, 0, -1.0, 0), psi)[2] - 0.6) < 1e-6
        assert abs(yaw((0, 0, 0.5, 0), psi)[2] + 0.3) < 1e-6
    turned = [yaw((0, 0, 1.0, 0), 0.3 - 0.012 * k)[2] for k in range(50)]  # a second of full right stick, turning
    assert all(abs(v + 0.6) < 1e-6 for v in turned)
    assert yaw((0, 0, 0.0, 0), -0.3)[2] == 0.0 and yaw((0, 0, 0.03, 0))[2] == 0.0, "let go (or resting a little off)"
    assert yaw((0, 1.0, 0.0, 0))[0] == np.float32(0.5) and yaw((0, -1.0, 0.0, 0))[0] == 0.0  # forward only
    assert stick_command((0, 1.0, 1.0, 0), False, 0.3, 0.5, 0.6, 1.0) == (0.0, 0.3)  # standing / not 'ok': nothing
    assert abs(yaw((0, 0, 1.0, 0)) - cmd_obs(0.0, 0.0, 0.3 - 0.6, 0.3)).max() < 1e-6
    print("sticks ok: right stick = yaw rate (full right -0.6 rad/s, let go 0 at once), left stick = forward speed")


def test_sweep_timing():
    """--sweep_timing. Without it a sweep carries no record (the queue's fourth element None) and nothing is timed; with
    it each sweep's record gets the callback, pick-up, state history, encoder and publish times in order, a skipped
    sweep its reason (a wait for the state history that ran out is flagged), rows land in the CSV and the status line
    has every stage."""
    import csv
    import tempfile

    from onrobot.robot_loop import SweepTiming

    now = time.monotonic()
    pts, ok, ts = sweep(floor(0.79), now - 0.1, now - 0.01)
    lv = livox()
    lv.take(pts, ok, ts)
    assert lv.get()[3] is None, "no --sweep_timing: no record"
    sp, perc, ctrl = perception(now - 0.2, now, now - 0.01)
    assert sp.step((pts, ok, ts), now) == "" and sp.step((pts, ok, ts, None), now) == "", "3- and 4-element sweeps"
    lv.take(pts, ok, ts + 0.1, {"t_cb0": time.monotonic(), "t_hdr": now})  # ends past the history (+0.09 s)
    good = (pts, ok, ts, {"t_cb0": now - 0.005, "t_hdr": now - 0.1, "t_cb1": now - 0.004})
    late = lv.get()
    assert late[3]["t_cb1"] >= late[3]["t_cb0"], "take stamps the callback's exit"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sub", "timing.csv")
        sp, perc, ctrl = perception(now - 0.2, now, now - 0.01, lidar=FakeLidar([good, late]))
        sp.timing = SweepTiming(path, flush=1, log="")
        th = threading.Thread(target=sp.run, daemon=True)
        th.start()
        t0 = time.monotonic()
        while sp.timing.n < 2 and time.monotonic() - t0 < 2.0:
            time.sleep(0.01)
        assert sp.timing.n == 2, sp.timing.n
        g, b = good[3], late[3]
        assert (
            g["skip"] == ""
            and not g["odo_timeout"]
            and g["t_cb1"] <= g["t_get"] <= g["t_odo"] <= g["t_scan0"] <= g["t_scan1"] <= g["t_pub"]
        )
        assert g["t_end"] == float(ts.max()) and g["lag_get"] > 0, (
            "the history reached past the sweep's end when it was taken"
        )
        assert "odometry" in b["skip"] and b["odo_timeout"] and b["t_odo"] - b["t_get"] >= 0.09 and "t_pub" not in b
        rows = list(csv.DictReader(open(path)))
        assert len(rows) == 2 and rows[0]["skip"] == "" and "odometry" in rows[1]["skip"] and rows[1]["t_pub"] == "", (
            rows
        )
        assert rows[1]["odo_timeout"] == "1" and float(rows[0]["t_pub"]) > float(rows[0]["t_end"])
        text = sp.timing.summary()
        assert all(f"{k} " in text for k, _, _ in SweepTiming.STAGES) and "1 odometry timeouts, 1 skipped" in text, text
    print("sweep timing ok:", text)


if __name__ == "__main__":
    for fn in (
        test_history_interpolates,
        test_deskew_between_steps,
        test_sweep_deskew,
        test_freshness,
        test_age_input_held,
        test_stalled_sensors,
        test_stray_stamps_recover,
        test_depth_matching,
        test_warm_up_shapes,
        test_sigma_reaches_the_policy,
        test_dead_perception_thread,
        test_self_filter,
        test_sweep_drops_body,
        test_ground_check,
        test_sticks_are_rates,
        test_sweep_timing,
    ):
        try:
            fn()
        except unittest.SkipTest as e:
            print(f"{fn.__name__} skipped: {e}")
