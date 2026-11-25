"""The policy process on the G1: the bridge's state (onrobot/bridge.py, UDP), the MID-360 (livox_ros_driver2, ROS 2
PointCloud2 with per-point time stamps) and the D435 (pyrealsense2) in; joint targets out to the bridge, which owns the
motors and their watchdog. The same runtime and de-skew as the MuJoCo sim2sim (scripts/sim2sim.py).

Threads: the 50 Hz control loop (the IMU's heading, the policy) and a perception loop that encodes each LiDAR sweep as
it completes (de-skewed with the sensor poses, the robot's own body removed, the depth frame nearest its end moved to
the sweep's end) and publishes its map with the sweep's pose; the map's age is whatever the encoder took (the policy
trained with 20-160 ms). A map older than the policy trained on stands the robot in place; a much older one, a silent
sensor or a dead perception thread stops the targets, and the bridge's watchdog drops into damping (``Freshness``). No
targets either until a sweep shows the floor where a standing robot's is (``ground_check``: the LiDAR's frame
convention). Commands from the remote, both in the body frame and back to zero when the stick is let go: left stick
forward = vx (0 .. --vx_max), right stick sideways = yaw rate (+-turn_rate).
--record hands each sweep and control step to onrobot/recorder.py, another process (RecordTap: it never waits on it).
onrobot/test_robot_loop.py checks this loop's parts without devices.

Usage on the robot (onrobot/run_policy.sh starts everything): python onrobot/robot_loop.py deploy/sole_g1
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import signal
import socket
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from onrobot.bridge import STATE_FMT, STATE_PORT, TARGET_FMT, TARGET_PORT, N
from onrobot.runtime import Bundle, Controller, Mount, Perception, cmd_obs, depth_image_points, heading, wrap
from onrobot.state import (
    Kinematics,
    deskew,
    inside_boxes,
    interp_poses,
    relative_attitude,
    sensor_pose,
    so3_exp,
    so3_log,
    yaw_change,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# How fresh the map must be. The policy trained on maps up to perception_latency_trained_steps[1] +
# perception_period_steps - 1 control steps old; older than that (+ AGE_MARGIN_S) the robot stands in place (zero
# command), and a map older than MAP_STOP_S, a sensor silent for SENSOR_TIMEOUT_S or a dead perception thread stops the
# targets: the bridge's watchdog (STALE_S) then drops the motors into damping.
AGE_MARGIN_S = 0.04  # [s] timing jitter: the encoder's time, the control step the odometry waits for
MAP_STOP_S = 0.5  # [s]
SENSOR_TIMEOUT_S = 0.3  # [s] three LiDAR sweeps, 18 depth frames
CLOCK_TOL_S = 0.05  # [s] sensor stamps further ahead of this machine's monotonic clock are on another time base
# [s] a depth frame further from its sweep's end is not used (training: stamps 0-30 ms off, 5 % of frames the scan
# before's)
DEPTH_MAX_LAG_S = 0.1
DEPTH_KEEP_S = MAP_STOP_S + DEPTH_MAX_LAG_S  # [s] depth frames kept, so a sweep that comes in late still finds its own
DESKEW_DT = 0.001  # [s] a sweep's points take the sensor pose interpolated on this grid (1 mm at 1 m turning 1 rad/s)
# LiDAR returns this close to the sensor are the robot's own head and shoulders (0.11-0.32 m on the G1; the floor is
# more than 1 m away and walking terrain never comes this close to the head). A few slip past the body boxes, and two
# such returns a sweep made the encoder paint obstacles up to 36 cm high at the feet
LIDAR_SELF_RANGE = 0.35  # [m]
MAX_SWEEP_S = 0.3  # [s] a sweep whose points span longer is skipped (0.1 s each: the de-skew grid of a sweep with stray
# stamps would take gigabytes)
# --record hands each published sweep (TCP) and each control step (UDP) to onrobot/recorder.py on this port
RECORD_PORT = 47301
# a control step's row (float64) for the recorder: these fields, then the policy's lookup points (K, 2) flattened when
# it stepped (target and action NaN when it did not); mode and status as indices into MODES and STATUSES
STEP_FIELDS = (
    ("t", 1),
    ("t_state", 1),
    ("mode", 1),
    ("status", 1),
    ("vx", 1),
    ("heading_target", 1),
    ("psi", 1),
    ("t_scan", 1),
    ("step_ms", 1),
    ("pose", 4),
    ("q", N),
    ("dq", N),
    ("tau", N),
    ("quat", 4),
    ("gyro", 3),
    ("sticks", 4),
    ("target", N),
    ("action", N),
)
MODES, STATUSES = ("DAMP", "STAND", "POLICY"), ("ok", "stand", "stop")
STICK_DEADZONE = 0.05  # a stick this close to its centre reads 0 (a released stick rests a few hundredths off)
# The MID-360's frame: meta.json's lidar mount (sole.deploy.runtime.LIDAR_MOUNT) turns the raw sensor-frame cloud upside
# down itself, so livox_ros_driver2 must publish it unrotated (MID360_config.json lidar_configs extrinsic_parameter all
# 0); a config that rotates it (roll 180) has it turned twice, the floor above the robot. Before any targets a sweep
# must show a level floor about a standing pelvis height below (ground_check)
GROUND_TOL = 0.15  # [m] the floor's depth below the pelvis against meta nominal_pelvis (0.75; standing ~0.79)
GROUND_TILT = math.radians(10)
GROUND_MIN = 500  # floor returns 0.4-2.5 m out (a sweep has ~20000 points, about half of them there on a floor)


class StateLink:
    """The newest robot state from the bridge; ``t`` is when the bridge received it (monotonic clock, this machine)."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", STATE_PORT))
        self.lock, self.st = threading.Lock(), None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        size = struct.calcsize(STATE_FMT)
        while True:
            data = self.sock.recv(4096)
            if len(data) != size:
                continue
            v = struct.unpack(STATE_FMT, data)
            st = {
                "t": v[0],
                "q": np.array(v[1 : 1 + N]),
                "dq": np.array(v[1 + N : 1 + 2 * N]),
                "tau": np.array(v[1 + 2 * N : 1 + 3 * N]),
                "quat": np.array(v[1 + 3 * N : 5 + 3 * N]),
                "gyro": np.array(v[5 + 3 * N : 8 + 3 * N]),
                "keys": v[11 + 3 * N],
                "sticks": v[12 + 3 * N : 16 + 3 * N],
                "mode": ("DAMP", "STAND", "POLICY")[v[16 + 3 * N]],
            }
            with self.lock:
                self.st = st

    def get(self):
        with self.lock:
            return self.st


def stamp_problem(ts: np.ndarray, now: float) -> str:
    """Why a sweep's point times (monotonic clock) are no use at time ``now``, '' if they are fine."""
    t_end = float(ts.max())
    if not np.isfinite(ts).all() or t_end - float(ts.min()) > MAX_SWEEP_S:
        return f"its points span {t_end - float(ts.min()):.3g} s (stray time stamps?)"
    if t_end > now + CLOCK_TOL_S:
        return f"its stamps are {t_end - now:.2f} s ahead of this machine's clock (the driver's time base?)"
    return ""


class LivoxSweeps:
    """Complete MID-360 sweeps from livox_ros_driver2 (xfer_format 0: PointCloud2 with x, y, z and a per-point
    ``timestamp`` in ns), one message per 0.1 s: points (n, 3) in the sensor's own frame, unrotated (the driver's
    extrinsic_parameter all 0: meta.json's mount turns them upside down), their times [s, monotonic clock]. ``t_rx``:
    when the last sweep ending after the one before came in."""

    def __init__(self, topic: str = "/livox/lidar", timing: bool = False):
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import PointCloud2

        sigint = signal.getsignal(signal.SIGINT)
        rclpy.init()
        # rclpy's SIGINT handler only shuts its context down, and Ctrl-C would not stop the process: restore what was
        # there (Python's KeyboardInterrupt, or ignored in a launcher's background job)
        signal.signal(signal.SIGINT, sigint)
        self.node = Node("sole_lidar")
        self.q = collections.deque(maxlen=2)
        self.t_rx, self.t_last, self.stale = -math.inf, -math.inf, 0
        self.timing = timing  # --sweep_timing: each sweep carries its callback times (SweepTiming)
        self.node.create_subscription(PointCloud2, topic, self._cb, 5)
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    def _cb(self, msg):
        info = None
        if self.timing:  # the callback's entry and the driver's header stamp, on the monotonic clock
            info = {"t_cb0": time.monotonic()}
            info["t_hdr"] = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec + (time.monotonic() - time.time())
        f = {x.name: x.offset for x in msg.fields}
        raw = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, msg.point_step)
        xyz = np.stack([raw[:, f[k] : f[k] + 4].copy().view(np.float32)[:, 0] for k in ("x", "y", "z")], -1)
        # driver stamps are wall-clock (PTP, or this machine's clock at the packet without sync), moved to the monotonic
        # clock with the offset now (an offset taken once would misplace every sweep after a clock change)
        t = raw[:, f["timestamp"] : f["timestamp"] + 8].copy().view(np.float64)[:, 0] * 1e-9 + (
            time.monotonic() - time.time()
        )
        ok = np.isfinite(xyz).all(-1) & (np.linalg.norm(xyz, axis=-1) > 0.1)
        self.take(xyz, ok, t, info)

    def take(self, xyz: np.ndarray, ok: np.ndarray, t: np.ndarray, info: dict | None = None):
        """A sweep; one not ending after the last (sent again, or stamps that stopped) is no news. Only a sweep with
        usable stamps (stamp_problem) sets the last end and counts as news, so one stray stamp ahead of the clock cannot
        make every good sweep after it look old. Sweeps with bad stamps still go to the perception thread, which logs
        why it skips them. The queue holds (points, validity, times, info): ``info`` is the sweep's timing record under
        --sweep_timing, else None."""
        if not len(t) or float(t.max()) <= self.t_last:
            self.stale += 1
            return
        if info is not None:
            info["t_cb1"] = time.monotonic()
        self.q.append((xyz, ok, t, info))
        if not stamp_problem(t, time.monotonic()):
            self.t_last = float(t.max())
            self.t_rx = time.monotonic()

    def get(self):
        return self.q.popleft() if self.q else None


class RealSenseDepth:
    """The last DEPTH_KEEP_S of D435 depth frames [m] with their capture times (monotonic clock) and the intrinsics.
    ``t_rx``: when the last frame stamped after the one before came in; ``dropped``: frames whose stamps were of no use
    (on the camera's own clock, or ahead of this machine's); ``error``: the camera's last failure (its thread keeps
    trying); ``restarts``: how often the stream was opened again. The G1's head D435i can drop off USB (protocol errors,
    re-enumeration) and come back as a new device, which a running pipeline never sees: after two failed frames the
    pipeline is stopped and opened again until the camera answers (also when it is missing at start)."""

    FRAME_TIMEOUT_MS = 1000

    def __init__(self, w: int = 480, h: int = 270, fps: int = 60):
        import pyrealsense2 as rs

        self.rs, self.pipe = rs, None
        self.cfg = rs.config()
        self.cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        self.scale, self.K = None, None
        self.lock, self.frames = threading.Lock(), collections.deque(maxlen=int(DEPTH_KEEP_S * fps) + 1)
        self.t_rx, self.repeats, self.dropped, self.error, self.restarts = -math.inf, 0, 0, None, -1
        try:
            self._start()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
        threading.Thread(target=self._run, daemon=True).start()

    def _start(self):
        if self.pipe is not None:
            try:
                self.pipe.stop()
            except Exception:
                pass
        self.pipe = self.rs.pipeline()
        prof = self.pipe.start(self.cfg)
        dev = prof.get_device().first_depth_sensor()
        dev.set_option(self.rs.option.global_time_enabled, 1)
        self.scale = dev.get_depth_scale()
        intr = prof.get_stream(self.rs.stream.depth).as_video_stream_profile().get_intrinsics()
        self.K = (intr.fx, intr.fy, intr.ppx, intr.ppy)
        self.restarts += 1

    def _run(self):
        fails = 0 if self.K is not None else 2
        while True:
            try:
                if fails >= 2:
                    self._start()
                    fails = 0
                fr = self.pipe.wait_for_frames(self.FRAME_TIMEOUT_MS).get_depth_frame()
                fails = 0
                # global time (or the host's arrival time) is this machine's wall clock, moved to the monotonic clock
                # with the offset now. Until librealsense has mapped the camera's clock, frames carry the camera's own
                # time: dropped, not compared with the LiDAR's
                if fr.get_frame_timestamp_domain() == self.rs.timestamp_domain.hardware_clock:
                    self.dropped += 1
                    self.error = "a frame stamped on the camera's own clock (global time not mapped yet)"
                    continue
                stamp = fr.get_timestamp() * 1e-3 + (time.monotonic() - time.time())
                self.take(np.asanyarray(fr.get_data()).astype(np.float32) * self.scale, stamp)
            except Exception as e:  # a stalled camera (wait_for_frames times out) or a lost link: t_rx stops advancing
                self.error = f"{type(e).__name__}: {e}"
                fails += 1
                time.sleep(0.5 if fails > 2 else 0.01)

    def take(self, img: np.ndarray, stamp: float):
        """A frame; one stamped no later than the last (sent again) is no news, one stamped ahead of this machine's
        clock is dropped (kept, it would make every later frame look like a repeat until the clock caught up)."""
        with self.lock:
            if not stamp <= time.monotonic() + CLOCK_TOL_S:  # also a NaN stamp
                self.dropped += 1
                return
            if self.frames and stamp <= self.frames[-1][1]:
                self.repeats += 1
                return
            self.frames.append((img, stamp))
            self.t_rx = time.monotonic()

    def near(self, t: float, t_max: float):
        """The kept frame (image, stamp) stamped closest to ``t`` and not after ``t_max``, or None."""
        with self.lock:
            fs = [f for f in self.frames if f[1] <= t_max]
        return min(fs, key=lambda f: abs(f[1] - t)) if fs else None


class PoseHistory:
    """The pelvis pose (0, 0, heading, 0), R_rel and heading at each control step, with the body's self-filter boxes
    then (Kinematics.body_boxes), stamped with the time of the state they came from (the bridge's receive time, the
    sensors' clock), to place sensor data taken between them."""

    def __init__(self, n: int = 100):
        self.h = collections.deque(maxlen=n)
        self.lock = threading.Lock()

    def add(self, t: float, pose: np.ndarray, R_rel: np.ndarray, psi: float, boxes=None):
        with self.lock:
            if self.h and t <= self.h[-1][0]:  # the same state again: the times must increase
                return
            self.h.append((t, pose.copy(), R_rel.copy(), psi, boxes))

    def last_t(self) -> float:
        with self.lock:
            return self.h[-1][0] if self.h else -math.inf

    def snapshot(self) -> Track:
        with self.lock:
            return Track(list(self.h))


class Track:
    """A snapshot of the history as arrays, for consistent lookups: data taken between two control steps is placed
    between their poses."""

    def __init__(self, entries: list):
        self.t = np.array([e[0] for e in entries], np.float64)
        self.pose = np.array([e[1] for e in entries], np.float64).reshape(-1, 4)
        self.R = np.array([e[2] for e in entries], np.float64).reshape(-1, 3, 3)
        self.psi = np.array([e[3] for e in entries], np.float64)
        self.boxes = [e[4] for e in entries]

    def __len__(self) -> int:
        return len(self.t)

    def bracket(self, ts) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The steps before and after each time and how far between them it is (held at the ends)."""
        ts = np.atleast_1d(np.asarray(ts, np.float64))
        if len(self.t) == 1:
            z = np.zeros(len(ts), np.int64)
            return z, z, np.zeros(len(ts))
        i = np.clip(np.searchsorted(self.t, ts, side="right") - 1, 0, len(self.t) - 2)
        return i, i + 1, np.clip((ts - self.t[i]) / (self.t[i + 1] - self.t[i]), 0.0, 1.0)

    def nearest(self, ts) -> np.ndarray:
        i, j, f = self.bracket(ts)
        return np.where(f > 0.5, j, i)

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        """The pose (x, y, heading, z), R_rel and heading at time ``t``."""
        i, j, f = self.bracket(t)
        i, j, f = int(i[0]), int(j[0]), float(f[0])
        pose = self.pose[i] + f * (self.pose[j] - self.pose[i])
        pose[2] = self.pose[i, 2] + f * wrap(self.pose[j, 2] - self.pose[i, 2])
        R = self.R[i] @ so3_exp(f * so3_log(self.R[i].T @ self.R[j]))
        return pose, R.astype(np.float32), wrap(self.psi[i] + f * wrap(self.psi[j] - self.psi[i]))

    def sensor_poses(self, ts, mount: Mount) -> np.ndarray:
        """A head sensor's poses (n, 4, 4) in the odometry frame at times ``ts``."""
        i, j, _ = self.bracket([np.min(ts), np.max(ts)])
        a, b = int(i[0]), int(j[1]) + 1  # the steps around the times
        T = np.stack([sensor_pose(p, R, mount) for p, R in zip(self.pose[a:b], self.R[a:b])])
        return interp_poses(self.t[a:b], T, ts)


def ground_check(pts: np.ndarray, ok: np.ndarray, nominal: float) -> tuple[bool, str]:
    """A standing robot's LiDAR points in the pelvis's heading frame (n, 3) and validity -> whether the returns 0.4-2.5
    m out below the pelvis are a level floor about ``nominal`` (meta nominal_pelvis) down, and what they showed."""
    hint = (
        "(is the cloud turned twice? livox_ros_driver2's extrinsic_parameter must be all 0, meta.json's mount turns it "
        "upside down; or is the robot not standing on a level floor?)"
    )
    r = np.linalg.norm(pts[:, :2], axis=-1)
    below = pts[ok & (r > 0.4) & (r < 2.5) & (pts[:, 2] < -0.3)].astype(np.float64)
    if len(below) < GROUND_MIN:
        return False, f"{len(below)} returns 0.4-2.5 m out below the pelvis, want {GROUND_MIN} {hint}"
    z = float(np.median(below[:, 2]))
    flat = below[np.abs(below[:, 2] - z) < 0.05]
    if len(flat) < GROUND_MIN:
        return False, f"the returns below the pelvis are no floor ({len(flat)} within 5 cm of their median) {hint}"
    n = np.linalg.svd(flat - flat.mean(0), full_matrices=False)[2][-1]
    tilt = math.acos(min(1.0, abs(float(n[2]))))
    msg = f"floor {-z:.2f} m below the pelvis (nominal {nominal:.2f}), tilted {math.degrees(tilt):.0f} deg"
    if abs(z + nominal) > GROUND_TOL or tilt > GROUND_TILT:
        return False, f"{msg} {hint}"
    return True, msg


class Freshness:
    """What the controller may do with its map now: 'ok', 'stand' (older than the policy trained on: a zero command) or
    'stop' (no targets: the bridge's watchdog damps), and why."""

    def __init__(
        self, meta: dict, margin: float = AGE_MARGIN_S, stop: float = MAP_STOP_S, timeout: float = SENSOR_TIMEOUT_S
    ):
        # the oldest map age trained [control steps]
        self.age_steps = max(meta["perception_latency_trained_steps"]) + meta["perception_period_steps"] - 1
        self.max_age = (self.age_steps + 1) * meta["control_dt"] + margin
        self.stop, self.timeout = stop, timeout

    def __call__(
        self, now: float, t_scan: float | None, perception_alive: bool, rx: dict[str, float]
    ) -> tuple[str, str]:
        """``t_scan``: the current map's scan time (None: no map); ``rx``: each sensor's last new data [s, monotonic
        clock]."""
        if not perception_alive:
            return "stop", "the perception thread died"
        for k, t in rx.items():
            if now - t > self.timeout:
                return "stop", f"nothing new from the {k} for {now - t:.2f} s"
        if t_scan is None:
            return "stop", "no map yet"
        age = now - t_scan
        if age > self.stop:
            return "stop", f"the map is {age:.2f} s old"
        if age > self.max_age:
            return (
                "stand",
                f"the map is {1000 * age:.0f} ms old (trained up to {1000 * self.max_age:.0f} ms): standing in place",
            )
        return "ok", ""


class SweepPerception:
    """The perception thread: each complete LiDAR sweep de-skewed with the odometry's sensor poses (interpolated to each
    point's time), the returns on the robot's own body dropped (its boxes at each point's control step; training never
    saw the body), the depth frame nearest its end (body dropped too) moved to the sweep's end, encoded and published
    with the sweep's pose. Sweeps it cannot use are skipped (``step`` says why); an exception ends the thread with
    ``error`` set, which the control loop sees. Until a sweep passes ``ground_check``, ``ground_ok`` is False."""

    def __init__(
        self,
        meta: dict,
        perc: Perception,
        ctrl: Controller,
        lock,
        hist: PoseHistory,
        lidar,
        depth,
        half: np.ndarray,
        map_stop: float = MAP_STOP_S,
    ):
        self.m, self.perc, self.ctrl, self.lock, self.hist, self.lidar, self.depth = (
            meta,
            perc,
            ctrl,
            lock,
            hist,
            lidar,
            depth,
        )
        self.half, self.map_stop = half, map_stop
        self.lidar_m = Mount(meta["waist"], meta["lidar"]["pos"], meta["lidar"]["rpy"])
        self.depth_m = Mount(meta["waist"], meta["depth"]["pos"], meta["depth"]["rpy"])
        self.psi_last, self.error, self.skipped = None, None, 0
        self.ground_ok, self.ground_why = False, "no sweep yet"
        self.tap = None  # called with each published sweep's inputs and map (onrobot/perception_check.py)
        self.timing = None  # SweepTiming (--sweep_timing): each sweep's stage times
        # (radius, height) [m]: on a gantry, returns higher than this above the stance ground within this radius are
        # dropped (the harness straps beside the head, at the LiDAR's height, make the encoder paint 0.4-0.7 m obstacles
        # around the feet; dropping returns > 0.8 m within 0.7 m brings them to ~0.04 m)
        self.harness = None

    def outside_harness(self, p: np.ndarray) -> np.ndarray:
        """Which points in the pelvis's heading frame lie outside the harness zone (all of them without one)."""
        if self.harness is None:
            return np.ones(len(p), bool)
        r, h = self.harness
        return ~((np.hypot(p[:, 0], p[:, 1]) < r) & (p[:, 2] + self.m["nominal_pelvis"] > h))

    def body_filter(self, pts: np.ndarray, ok: np.ndarray, k: np.ndarray, tr: Track, mount: Mount) -> np.ndarray:
        """Validity of sensor-frame points taken at history steps ``k``, without those on the robot's body then."""
        ok = ok.copy()
        for j in np.unique(k[ok]):
            if tr.boxes[j] is None:
                continue
            sel = np.nonzero(ok & (k == j))[0]
            ok[sel] = ~inside_boxes(mount.to_pelvis(pts[sel], tr.R[j]), *tr.boxes[j], self.half)
        return ok

    def step(self, sw, now: float) -> str:
        """One sweep (points, validity, times[, timing record]) at time ``now`` -> '' once its map is published, else
        why it was not. A timing record (dict, --sweep_timing) gets the encoder's start and end and the publish time."""
        pts, ok, ts = sw[:3]
        info = sw[3] if len(sw) > 3 else None
        t_end = float(ts.max())
        why = stamp_problem(ts, now)
        if why:
            return why
        if now - t_end > self.map_stop:
            return f"it ended {now - t_end:.2f} s ago"
        tr = self.hist.snapshot()
        if not len(tr) or tr.t[-1] < t_end:
            return "no odometry up to its end (the bridge's state?)"
        # the depth frame nearest the sweep's end among those the history reaches (one past the last step would take a
        # held pose: 8 cm off at 2 rad/s, 19 ms past), from the last DEPTH_KEEP_S, so a sweep that comes in late still
        # finds its own. Depth None: LiDAR only (a check; the encoder trained with both)
        fr = self.depth.near(t_end, float(tr.t[-1])) if self.depth is not None else None
        if self.depth is not None and (fr is None or abs(t_end - fr[1]) > DEPTH_MAX_LAG_S):
            return (
                "no depth frame" if fr is None else f"the depth frame is {1000 * (fr[1] - t_end):+.0f} ms from its end"
            )
        ok_raw = ok
        ok = self.body_filter(pts, ok, tr.nearest(ts), tr, self.lidar_m) & ((pts * pts).sum(-1) >= LIDAR_SELF_RANGE**2)
        # each point from the sensor's pose at its time, into the sensor frame at the sweep's end
        grid = np.arange(float(ts.min()), t_end + DESKEW_DT, DESKEW_DT)
        k = np.clip(np.round((ts - grid[0]) / DESKEW_DT).astype(np.int64), 0, len(grid) - 1)
        lp = deskew(pts.astype(np.float32), k, tr.sensor_poses(np.append(grid, t_end), self.lidar_m))
        pose_end, R_end, psi = tr.at(t_end)
        dp = dok = dok_raw = None
        if (
            fr is not None
        ):  # the depth frame's points, moved from where the camera was to where it is at the sweep's end
            dp, dok_raw = depth_image_points(fr[0], *self.depth.K, self.m)
            dok = self.body_filter(dp, dok_raw, np.full(len(dp), int(tr.nearest(fr[1])[0])), tr, self.depth_m)
            Td = tr.sensor_poses([fr[1], t_end], self.depth_m)
            rel = np.linalg.inv(Td[1]) @ Td[0]
            dp = (dp @ rel[:3, :3].T + rel[:3, 3]).astype(np.float32)
        if self.harness is not None:
            ok = ok & self.outside_harness(self.lidar_m.to_pelvis(lp, R_end))
            if dp is not None:
                dok = dok & self.outside_harness(self.depth_m.to_pelvis(dp, R_end))
        if not self.ground_ok:
            self.ground_ok, self.ground_why = ground_check(
                self.lidar_m.to_pelvis(lp, R_end), ok, self.m["nominal_pelvis"]
            )
        turn = 0.0 if self.psi_last is None else yaw_change(psi, self.psi_last)
        self.psi_last = psi
        t0 = time.monotonic()
        mu, S, sig = self.perc.scan(lp, ok, dp, dok, R_end, turn)  # sig: None without meta sigma
        t1 = time.monotonic()
        t_enc = t1 - t0
        with self.lock:
            self.ctrl.publish(mu, S, pose_end, t_end, sig)
        if info is not None:
            info.update(t_scan0=t0, t_scan1=t1, t_pub=time.monotonic())
        if self.tap is not None:
            self.tap(
                {
                    "lidar": lp,
                    "lidar_ok": ok,
                    "lidar_ok_raw": ok_raw,
                    "depth": dp,
                    "depth_ok": dok,
                    "depth_ok_raw": dok_raw,
                    "depth_frame": fr,
                    "R_rel": R_end,
                    "turn": turn,
                    "psi": psi,
                    "pose": pose_end,
                    "mu": mu,
                    "S": S,
                    "sig": sig,
                    "t_end": t_end,
                    "t_start": float(ts.min()),
                    "t_encode": t_enc,
                    "t_now": now,
                }
            )
        return ""

    def run(self):
        t_log = -math.inf
        try:
            while True:
                sw = self.lidar.get()
                if sw is None:
                    time.sleep(0.005)
                    continue
                t_get = time.monotonic()
                t_end, wait = float(sw[2].max()), t_get + 0.1
                lag = self.hist.last_t() - t_end
                while self.hist.last_t() < t_end and time.monotonic() < wait:  # the odometry reaches the sweep's end
                    time.sleep(0.002)
                t_odo = time.monotonic()
                info = sw[3] if len(sw) > 3 else None
                if info is not None:
                    info.update(
                        t_get=t_get,
                        lag_get=lag,
                        t_odo=t_odo,
                        odo_timeout=self.hist.last_t() < t_end,
                        t_end=t_end,
                        t_start=float(sw[2].min()),
                    )
                why = self.step(sw, t_odo)
                if info is not None and self.timing is not None:
                    info["skip"] = why
                    self.timing.add(info)
                if why:
                    self.skipped += 1
                    if time.monotonic() - t_log > 1.0:
                        t_log = time.monotonic()
                        print(f"[perception {t_log:.3f}] {self.skipped} sweeps skipped, the last: {why}", flush=True)
        except BaseException as e:
            self.error = f"{type(e).__name__}: {e}"
            raise


def record_message(f: dict, extra: dict) -> tuple[bytes, list]:
    """A sweep (SweepPerception.tap's dict) -> the recorder's message: a 4-byte length and a JSON header (the scalars,
    ``extra``, each array's name, dtype and shape), then the arrays' raw bytes in that order (onrobot/recorder.py
    read_message). The arrays are the sweep's own, not copied."""
    head, specs, arrays = dict(extra), [], []
    items = [(k, v) for k, v in f.items() if k != "depth_frame"]
    if f.get("depth_frame") is not None:
        items.append(("depth_img", f["depth_frame"][0]))
        head["depth_stamp"] = float(f["depth_frame"][1])
    for k, v in items:
        if isinstance(v, np.ndarray):
            v = np.ascontiguousarray(v)
            specs.append((k, v.dtype.str, v.shape))
            arrays.append(v)
        elif v is not None:
            head[k] = float(v)
    head["arrays"] = specs
    h = json.dumps(head).encode()
    return struct.pack("<I", len(h)) + h, arrays


class RecordTap:
    """--record: each published sweep and each control step to onrobot/recorder.py (another process: it writes them to
    disk and streams the map to a viewer), at as little cost to this process as it can. The tap keeps the
    sweep's own arrays (new each sweep, never changed after) in a one-slot holder and a sender thread writes their raw
    bytes to a local socket (the copy into the kernel runs without the GIL); a sweep still unsent when the next comes is
    dropped, and with no recorder listening nothing is sent (the sender tries again each second). A control step is one
    UDP datagram (STEP_FIELDS). Nothing here waits on the recorder."""

    def __init__(self, port: int = RECORD_PORT, extra=None):
        self.port, self.extra = port, extra or dict
        self.cv, self.f = threading.Condition(), None
        self.sent, self.dropped, self.connected = 0, 0, False
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.setblocking(False)
        threading.Thread(target=self._run, daemon=True).start()

    def sweep(self, f: dict):
        """SweepPerception.tap: on the perception thread, after its map is published."""
        f["t_tap"] = time.monotonic()
        with self.cv:
            self.dropped += self.f is not None
            self.f = f
            self.cv.notify()

    def step(self, row: np.ndarray):
        try:
            self.udp.sendto(row.tobytes(), ("127.0.0.1", self.port))
        except OSError:  # the recorder behind (its socket buffer full): this step is not recorded
            pass

    def _run(self):
        sock, t_retry = None, -math.inf
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.f is not None)
                f, self.f = self.f, None
            if sock is None and time.monotonic() >= t_retry:
                try:
                    sock = socket.create_connection(("127.0.0.1", self.port), timeout=0.2)
                    sock.settimeout(None)
                except OSError:
                    sock, t_retry = None, time.monotonic() + 1.0
            self.connected = sock is not None
            if sock is None:
                self.dropped += 1
                continue
            try:
                head, arrays = record_message(f, self.extra())
                sock.sendall(head)
                for v in arrays:
                    if v.nbytes:
                        sock.sendall(v.reshape(-1).view(np.uint8))
                self.sent += 1
            except (
                OSError
            ):  # the recorder stopped: the next sweep connects again (a restarted one is picked up at once)
                sock.close()
                sock, t_retry, self.connected = None, time.monotonic(), False
                self.dropped += 1


class LoopTiming:
    """--timing: every ``period`` s a line with the control steps' time from waking to the target sent, how late the
    loop woke, the longest gap between two targets and each map's age when a step first used it (its sweep's end to that
    step); with --record, the sweeps sent to the recorder and dropped."""

    def __init__(self, rec: RecordTap | None = None, period: float = 10.0):
        self.rec, self.period = rec, period
        self.t0, self.t_target, self.t_scan, self.gap = time.monotonic(), None, None, 0.0
        self.v = {"step": [], "late": [], "age": []}

    def step(self, t_wake: float, late: float, t_sent: float | None, t_scan: float | None):
        self.v["late"].append(1000 * late)
        if t_sent is not None:
            self.v["step"].append(1000 * (t_sent - t_wake))
            if self.t_target is not None:
                self.gap = max(self.gap, t_sent - self.t_target)
            self.t_target = t_sent
        if t_scan is not None and t_scan != self.t_scan:
            self.t_scan = t_scan
            self.v["age"].append(1000 * (t_wake - t_scan))
        if t_wake - self.t0 < self.period:
            return

        def p(k):
            x = self.v[k]
            return f"{np.percentile(x, 50):.1f}/{np.percentile(x, 99):.1f}/{max(x):.1f}" if x else "-"

        r = (
            ""
            if self.rec is None
            else (
                f" | recorder {'connected' if self.rec.connected else 'NOT connected'}, sweeps sent "
                f"{self.rec.sent} dropped {self.rec.dropped}"
            )
        )
        print(
            f"[timing {t_wake:.3f}] {len(self.v['late'])} steps in {t_wake - self.t0:.1f} s | step ms p50/p99/max "
            f"{p('step')} | "
            f"woke late ms {p('late')} | longest gap between targets {1000 * self.gap:.1f} ms | map age at first use "
            "ms "
            f"{p('age')} ({len(self.v['age'])} maps){r}",
            flush=True,
        )
        self.t0, self.gap = t_wake, 0.0
        self.v = {k: [] for k in self.v}


def udp_counters(inodes: set) -> tuple[int, int, int]:
    """(this machine's UDP receive-buffer overflows since boot (/proc/net/snmp RcvbufErrors), datagrams dropped on the
    sockets with these inodes, on all UDP sockets) from /proc/net/udp[6]'s per-socket ``drops``; -1 where unreadable."""
    rcvbuf = own = every = -1
    try:
        with open("/proc/net/snmp") as fh:
            rows = [r.split() for r in fh if r.startswith("Udp:")]
        rcvbuf = int(rows[1][rows[0].index("RcvbufErrors")])
    except (OSError, ValueError, IndexError):
        pass
    for path in ("/proc/net/udp", "/proc/net/udp6"):
        try:
            with open(path) as fh:
                next(fh)
                for r in fh:
                    c = r.split()
                    d = int(c[-1])
                    own, every = max(own, 0) + (d if c[9] in inodes else 0), max(every, 0) + d
        except (OSError, ValueError, IndexError, StopIteration):
            pass
    return rcvbuf, own, every


def own_socket_inodes() -> set:
    """The inodes of this process's sockets (to find its own rows in /proc/net/udp)."""
    out = set()
    try:
        for fd in os.listdir("/proc/self/fd"):
            try:
                link = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                continue
            if link.startswith("socket:["):
                out.add(link[8:-1])
    except OSError:
        pass
    return out


class SweepTiming:
    """--sweep_timing PATH: each LiDAR sweep's way from its last point to its map, all on the monotonic clock: t_end
    (the sweep's last point), t_hdr (the driver's header stamp), t_cb0 / t_cb1 (the rclpy callback's entry and exit),
    t_get (the perception thread takes it), t_odo (the state history has reached t_end; lag_get = hist.last_t() - t_end
    at t_get, odo_timeout if the 0.1 s wait ran out), t_scan0 / t_scan1 (the encoder), t_pub (map published), skip (why
    it was not, '' if it was), and the UDP drop counters at that time (udp_counters). Rows appended to PATH (CSV) every
    ``flush`` sweeps; ``summary`` gives p50 / p95 / max per stage over the last ``window`` sweeps, printed every
    ``period`` s with the prefix ``log`` (on the perception thread, after the sweep's map is out: never in the control
    loop). Without the flag nothing of this runs (LivoxSweeps passes no record)."""

    COLS = (
        "t_end",
        "t_start",
        "t_hdr",
        "t_cb0",
        "t_cb1",
        "t_get",
        "lag_get",
        "t_odo",
        "odo_timeout",
        "t_scan0",
        "t_scan1",
        "t_pub",
        "udp_rcvbuf_errors",
        "udp_drops_own",
        "udp_drops_all",
        "skip",
    )
    # stage name, (later, earlier): the driver, DDS and rclpy's take, the callback, the queue poll, the wait for the
    # state history, filters / de-skew / depth / ground check, the encoder, the publish; the total
    STAGES = (
        ("cb_in", "t_cb0", "t_end"),
        ("cb", "t_cb1", "t_cb0"),
        ("get", "t_get", "t_cb1"),
        ("odo", "t_odo", "t_get"),
        ("pre", "t_scan0", "t_odo"),
        ("enc", "t_scan1", "t_scan0"),
        ("pub", "t_pub", "t_scan1"),
        ("total", "t_pub", "t_end"),
    )

    def __init__(self, path: str, flush: int = 50, window: int = 300, log: str = "", period: float = 2.0):
        self.path, self.flush, self.log, self.period = path, flush, log, period
        self.rows, self.recent, self.n = [], collections.deque(maxlen=window), 0
        self.lock, self.inodes, self.t_log = threading.Lock(), set(), time.monotonic()
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        with open(path, "w") as fh:
            fh.write(",".join(self.COLS) + "\n")

    def add(self, info: dict):
        if self.n % 50 == 0:  # sockets come and go (DDS discovery): look again now and then
            self.inodes = own_socket_inodes()
        info["udp_rcvbuf_errors"], info["udp_drops_own"], info["udp_drops_all"] = udp_counters(self.inodes)
        self.n += 1
        with self.lock:
            self.recent.append(info)
            self.rows.append(info)
            rows = self.rows if len(self.rows) >= self.flush else None
            if rows is not None:
                self.rows = []
        if rows is not None:
            self.write(rows)
        now = time.monotonic()
        if self.log and now - self.t_log > self.period:
            self.t_log = now
            print(f"[{self.log} {now:.3f}] {self.summary()}", flush=True)

    def write(self, rows: list):
        def cell(r, k):
            v = r.get(k)
            if v is None:
                return ""
            if isinstance(v, bool):
                return str(int(v))
            if isinstance(v, str):
                return '"' + v.replace('"', "'") + '"'
            return repr(v) if isinstance(v, int) else f"{v:.6f}"

        with open(self.path, "a") as fh:
            fh.write("".join(",".join(cell(r, k) for k in self.COLS) + "\n" for r in rows))

    def summary(self) -> str:
        with self.lock:
            every = list(self.recent)
        rs = [r for r in every if not r.get("skip")]
        skipped, timeouts = len(every) - len(rs), sum(1 for r in every if r.get("odo_timeout"))
        if not rs:
            return f"no published sweeps yet ({skipped} skipped)"
        parts = []
        for name, a, b in self.STAGES:
            x = np.array([1000 * (r[a] - r[b]) for r in rs if r.get(a) is not None and r.get(b) is not None])
            if len(x):
                parts.append(f"{name} {np.percentile(x, 50):.0f}/{np.percentile(x, 95):.0f}/{x.max():.0f}")
        slow = sum(1 for r in rs if r["t_pub"] - r["t_end"] > 0.09)
        d0, d1 = rs[0], rs[-1]
        drops = ", ".join(
            f"{k[4:]} +{d1[k] - d0[k]}" for k in ("udp_rcvbuf_errors", "udp_drops_own", "udp_drops_all") if d0[k] >= 0
        )
        return (
            f"{len(rs)} sweeps: ms p50/p95/max {' | '.join(parts)} | > 90 ms {slow} ({100 * slow / len(rs):.1f} %) | "
            f"{timeouts} odometry timeouts, {skipped} skipped | UDP drops {drops or '-'}"
        )


def stick_command(
    sticks, walking: bool, psi: float, vx_max: float, turn_rate: float, gain: float
) -> tuple[float, float]:
    """The remote's sticks (lx, ly, rx, ry) -> (vx, heading target) for cmd_obs, both body-frame rates that go back to 0
    when a stick is let go: left stick forward = vx (0 .. vx_max), right stick sideways = yaw rate (+-turn_rate, right
    turns clockwise). The policy's yaw input is clip(gain * heading error) [rad/s, trained as a yaw-rate target]: the
    target goes where that gives the stick's rate, so the robot stops turning when the stick is let go."""
    lx, ly, rx, ry = (v if abs(v) > STICK_DEADZONE else 0.0 for v in sticks)
    if not walking:
        return 0.0, psi
    yaw_rate = max(-1.0, min(1.0, -rx * turn_rate))
    return max(0.0, ly) * vx_max, wrap(psi + yaw_rate / gain)


def warm_up(b: Bundle, n: int = 5):
    """A few dummy calls of both graphs before the loop starts: on the Orin the first TensorRT calls are slow, and the
    first map would come late enough for the loop to stop its targets."""
    m = b.meta
    g, mp = m["grid"], m["map"]
    S = np.ones((1, len(mp["s_yaws"]), mp["cx"], mp["cy"]), np.float32)  # the affordance at each of S_YAWS
    for _ in range(n):
        b.perception(
            np.zeros((1, m["memory"]["ch"], g["nx"], g["ny"]), np.float32),
            np.zeros((1, 4), np.float32),
            np.zeros((1, g["nz"], g["nx"], g["ny"]), np.float32),
            np.zeros(1, np.float32),
            np.zeros(1, np.float32),
        )
        b.policy(
            np.zeros((1, m["hist"], 93), np.float32),
            np.zeros((1, 3), np.float32),
            np.zeros((1, mp["cx"], mp["cy"]), np.float32),
            S,
            np.zeros((1, 4), np.float32),
            np.zeros((1, 4), np.float32),
            np.zeros(1, np.float32),
            np.full((1, mp["cx"], mp["cy"]), 0.02, np.float32) if m.get("sigma") else None,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--backend", default="tensorrt", help="onrobot.runtime.Bundle backend")
    ap.add_argument("--vx_max", type=float, default=0.5, help="forward speed at full stick [m/s] (trained up to 1.0)")
    ap.add_argument(
        "--turn_rate", type=float, default=0.6, help="yaw rate at full stick [rad/s] (the policy's yaw input: up to 1)"
    )
    ap.add_argument("--lidar_topic", default="/livox/lidar")
    ap.add_argument(
        "--age_margin", type=float, default=AGE_MARGIN_S, help="map age past the trained ones before standing still [s]"
    )
    ap.add_argument(
        "--map_stop", type=float, default=MAP_STOP_S, help="map age that stops the targets (the bridge damps) [s]"
    )
    ap.add_argument(
        "--sensor_timeout", type=float, default=SENSOR_TIMEOUT_S, help="a sensor silent this long stops the targets [s]"
    )
    ap.add_argument(
        "--harness",
        default="",
        help="R,H: on a gantry, drop sensor returns higher than H above the stance ground "
        "within R of the pelvis (the straps), e.g. 0.7,0.8",
    )
    ap.add_argument(
        "--record",
        action="store_true",
        help="each sweep and control step to onrobot/recorder.py (run_policy.sh "
        "starts it): the sensors, maps and steps on disk, the map live to a viewer (RecordTap)",
    )
    ap.add_argument("--timing", action="store_true", help="a line every 10 s with the loop's timing (LoopTiming)")
    ap.add_argument(
        "--sweep_timing",
        default="",
        metavar="PATH",
        help="each LiDAR sweep's stage times (callback, odometry "
        "wait, encoder, publish) to PATH (CSV) and a line every 2 s (SweepTiming)",
    )
    a = ap.parse_args()
    b = Bundle(a.bundle, a.backend)
    m = b.meta
    print(f"bundle {a.bundle}: policy {os.path.basename(m.get('source', {}).get('policy', '?'))}", flush=True)
    warm_up(b)
    ctrl, perc = Controller(b), Perception(b)
    kin = Kinematics(os.path.join(REPO, m["mjcf"]), m["joint_names"])
    hist = PoseHistory()
    link, lidar, depth = StateLink(), LivoxSweeps(a.lidar_topic, timing=bool(a.sweep_timing)), RealSenseDepth()
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    lock = threading.Lock()  # the controller's map
    sp = SweepPerception(m, perc, ctrl, lock, hist, lidar, depth, kin.box_half, a.map_stop)
    sp.harness = tuple(float(x) for x in a.harness.split(",")) if a.harness else None
    sp.timing = SweepTiming(a.sweep_timing, log="sweep timing") if a.sweep_timing else None
    rec = None
    if a.record:
        name = os.path.basename(os.path.normpath(a.bundle))
        rec = RecordTap(
            extra=lambda: {
                "bundle": name,
                "backend": a.backend,
                "depth_K": depth.K,
                "ground_ok": sp.ground_ok,
                "ground_why": sp.ground_why,
                "skipped": sp.skipped,
                "rec_sent": rec.sent,
                "rec_dropped": rec.dropped,
            }
        )
        sp.tap = rec.sweep
    timing = LoopTiming(rec) if a.timing else None
    th = threading.Thread(target=sp.run, daemon=True)
    th.start()
    fresh = Freshness(m, a.age_margin, a.map_stop, a.sensor_timeout)
    seq, nxt = 0, time.monotonic()
    status, t_log = "", -math.inf
    dt = m["control_dt"]
    while True:
        nxt += dt
        st = link.get()
        now = time.monotonic()
        if st is not None and now - st["t"] < 0.05:
            R_p, R_t = kin(st["quat"], st["q"])
            # no position estimate: the heading only (rotation-only de-skew)
            pose = np.array([0.0, 0.0, heading(R_p), 0.0])
            R_rel = relative_attitude(R_p, R_t)
            psi = heading(R_p)
            hist.add(st["t"], pose, R_rel, psi, kin.body_boxes())  # stamped with the state's own time
            with lock:
                t_scan = ctrl.t_scan if ctrl.map is not None else None
            s, why = fresh(
                now, t_scan, th.is_alive() and sp.error is None, {"LiDAR": lidar.t_rx, "depth camera": depth.t_rx}
            )
            if s != "stop" and not sp.ground_ok:
                s, why = "stop", f"LiDAR frame check: {sp.ground_why}"
            if s != status or (s != "ok" and now - t_log > 2.0):
                print(f"[robot_loop {now:.3f}] {s}{': ' + why if why else ''}", flush=True)
                status, t_log = s, now
            vx, target_heading = stick_command(
                st["sticks"], st["mode"] == "POLICY" and s == "ok", psi, a.vx_max, a.turn_rate, m["cmd"]["heading_gain"]
            )
            tgt = act = qloc = t_sent = None
            if s != "stop":
                with lock:  # the age input held within the trained ones (standing on an older map)
                    # the action executed since the last step: 0 while the bridge held its own pose, else the last
                    # target sent (decided by this step's mode, so the step after A reads the target the bridge took
                    # over with)
                    if st["mode"] != "POLICY":
                        ctrl.a_prev[:] = 0.0
                    tgt, act, qloc = ctrl.step(
                        st["q"],
                        st["dq"],
                        st["gyro"].astype(np.float32),
                        (-R_p[2, :]).astype(np.float32),
                        cmd_obs(vx, 0.0, target_heading, psi, m["cmd"]["heading_gain"]),
                        psi,
                        time.monotonic(),
                        age_max=fresh.age_steps,
                    )
                seq += 1
                out.sendto(struct.pack(TARGET_FMT, seq, time.monotonic(), *tgt), ("127.0.0.1", TARGET_PORT))
                t_sent = time.monotonic()
            if rec is not None:  # after the target is out: what the policy saw and did this step
                nan = np.full(N, np.nan)
                rec.step(
                    np.concatenate(
                        (
                            [
                                now,
                                st["t"],
                                MODES.index(st["mode"]),
                                STATUSES.index(s),
                                vx,
                                target_heading,
                                psi,
                                math.nan if t_scan is None else t_scan,
                                math.nan if t_sent is None else 1000 * (t_sent - now),
                            ],
                            pose,
                            st["q"],
                            st["dq"],
                            st["tau"],
                            st["quat"],
                            st["gyro"],
                            st["sticks"],
                            nan if tgt is None else tgt,
                            nan if act is None else act,
                            () if qloc is None else np.ravel(qloc),
                        )
                    )
                )
            if timing is not None:
                timing.step(now, now - (nxt - dt), t_sent, t_scan)
        if nxt < time.monotonic() - dt:  # an overrun: the next step starts at once, then every dt (catching up with
            nxt = time.monotonic()  # back-to-back steps would send a burst of targets, history frames ms apart)
        time.sleep(max(0.0, nxt - time.monotonic()))


if __name__ == "__main__":
    main()
