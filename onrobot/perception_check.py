"""The encoder check: the SOLE encoder on the G1's own sensors, without the policy. The same sweep pipeline as
robot_loop.py (the MID-360 sweep de-skewed with the sensor poses, the robot's body removed, the D435 frame nearest its
end moved to the sweep's end, the encoder) on the real devices, each sweep streamed over TCP to a viewer on another
machine. It never sends a joint target and starts no bridge: nothing here can move the robot (Unitree's controller may
keep it standing or walking).

--policy adds the shadow policy (Shadow): the controller on every control step, its targets and lookup points reported
and streamed, never sent.

Processes on the robot (onrobot/run_perception_check.sh starts all three):
  onrobot/state_tap/build/state_tap eth0     read-only rt/lowstate -> the bridge's state packet (UDP 127.0.0.1:47210)
  onrobot/mid360/run_lidar.sh                livox_ros_driver2 -> /livox/lidar (PointCloud2, per-point times, raw frame)
  python3 onrobot/perception_check.py BUNDLE this process: D435, state, encoder, TCP server (port 47300)

Stream: each message is a 4-byte little-endian length and an .npz (``pack`` / ``unpack``): the sweep's encoder inputs
(LiDAR points in its frame at the sweep's end, depth points in camera_link, validity before and after the body filter,
R_rel, turn), the map (mu, S), the depth image (2x downsampled, mm), the robot state at the sweep's end (quat, q) and
timing / status in ``info`` (JSON). Enough to re-run the encoder offline on a recording.
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import math
import os
import socket
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from onrobot.bridge import joint_limits
from onrobot.robot_loop import (
    REPO,
    Freshness,
    LivoxSweeps,
    PoseHistory,
    RealSenseDepth,
    StateLink,
    SweepPerception,
    SweepTiming,
)
from onrobot.runtime import Bundle, Controller, Perception, cmd_obs, heading
from onrobot.state import Kinematics, relative_attitude

PORT = 47300
HEARTBEAT_S = 1.0  # [s] an empty message after this long without a frame, so a viewer that reconnects while the sensors
# are down does not leave a server thread waiting forever


def pack(frame: dict) -> bytes:
    """A frame (arrays and an ``info`` dict) -> one length-prefixed .npz message."""
    buf = io.BytesIO()
    arrays = {k: v for k, v in frame.items() if k != "info" and v is not None}
    np.savez(buf, info=np.array(json.dumps(frame.get("info", {}))), **arrays)
    data = buf.getvalue()
    return struct.pack("<I", len(data)) + data


def unpack(data: bytes) -> dict:
    z = np.load(io.BytesIO(data))
    out = {k: z[k] for k in z.files if k != "info"}
    out["info"] = json.loads(str(z["info"]))
    return out


def recv_frame(sock: socket.socket) -> bytes:
    """One message's .npz bytes, b"" for a heartbeat (raises ConnectionError at the stream's end)."""

    def exact(n: int) -> bytes:
        b = bytearray()
        while len(b) < n:
            chunk = sock.recv(n - len(b))
            if not chunk:
                raise ConnectionError("stream closed")
            b += chunk
        return bytes(b)

    n = struct.unpack("<I", exact(4))[0]
    return exact(n) if n else b""


class MapSink:
    """Stands in for the Controller: keeps the newest published map (and hands it to a shadow policy's Controller)."""

    def __init__(self, ctrl=None):
        self.map, self.t_scan, self.n, self.ctrl = None, None, 0, ctrl

    def publish(self, mu, S, scan_pose, t_scan: float = 0.0, sig=None):
        self.map, self.t_scan = (mu, S, scan_pose), t_scan
        self.n += 1
        if self.ctrl is not None:
            self.ctrl.publish(mu, S, scan_pose, t_scan, sig)


class Streamer:
    """A TCP server sending the newest frame to every connected viewer; the encoder never waits on a slow viewer."""

    def __init__(self, port: int):
        self.cv = threading.Condition()
        self.frame, self.seq, self.clients = None, 0, []
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", port))
        srv.listen(4)
        threading.Thread(target=self._accept, args=(srv,), daemon=True).start()

    def _accept(self, srv):
        while True:
            c, addr = srv.accept()
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[perception_check] viewer connected from {addr[0]}", flush=True)
            threading.Thread(target=self._serve, args=(c, addr), daemon=True).start()

    def _serve(self, c, addr):
        seen = self.seq
        with self.cv:
            self.clients.append(addr)
        try:
            while True:
                with self.cv:
                    fresh = self.cv.wait_for(lambda: self.seq != seen, HEARTBEAT_S)  # noqa: B023  (called at once)
                    seen, frame = self.seq, self.frame
                c.sendall(pack(frame) if fresh else struct.pack("<I", 0))  # no frame for a while: an empty heartbeat
        except OSError:
            pass
        finally:
            with self.cv:
                self.clients.remove(addr)
            c.close()
            print(f"[perception_check] viewer {addr[0]} left", flush=True)

    def push(self, frame: dict):
        with self.cv:
            self.frame, self.seq = frame, self.seq + 1
            self.cv.notify_all()


class Stats:
    """Rolling timings for the status line."""

    def __init__(self, n: int = 50):
        self.n, self.v = n, {}

    def add(self, k: str, x: float):
        self.v.setdefault(k, []).append(x)
        self.v[k] = self.v[k][-self.n :]

    def get(self, k: str) -> tuple[float, float]:
        x = self.v.get(k)
        return (float(np.mean(x)), float(np.percentile(x, 95))) if x else (math.nan, math.nan)


def rot2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]], np.float32)


def sweep_frame(f: dict, quat, q, depth_K) -> tuple[dict, dict]:
    """A sweep (SweepPerception.tap's dict; onrobot/recorder.py's too) with the robot's state at its end and the depth
    camera's intrinsics -> the stream's frame without ``info``, and the sweep's part of ``info``."""
    fr = f["depth_frame"]
    lflag = np.where(f["lidar_ok"], 1, np.where(f["lidar_ok_raw"], 2, 0)).astype(np.uint8)  # 1 used, 2 on the body
    frame = {
        "lidar": f["lidar"].astype(np.float32),
        "lidar_flag": lflag,
        "R_rel": f["R_rel"],
        "turn": np.float32(f["turn"]),
        "mu": f["mu"],
        "S": f["S"],
        "quat": np.asarray(quat, np.float32),
        "q": np.asarray(q, np.float32),
    }
    if f.get("sig") is not None:  # a meta "sigma" bundle: the heights' sigma (CX, CY) rides along (stream and recorder)
        frame["sig"] = np.asarray(f["sig"], np.float32)
    info = {
        "t_end": f["t_end"],
        "t_start": f["t_start"],
        "t_now": f["t_now"],
        "psi": f["psi"],
        "encode_ms": 1000 * f["t_encode"],
        "n_lidar": int(len(lflag)),
        "n_lidar_used": int((lflag == 1).sum()),
        "n_lidar_body": int((lflag == 2).sum()),
    }
    if fr is not None:
        frame["depth"] = f["depth"].astype(np.float32)
        frame["depth_flag"] = np.where(f["depth_ok"], 1, np.where(f["depth_ok_raw"], 2, 0)).astype(np.uint8)
        img = fr[0][::2, ::2]
        frame["depth_img"] = np.clip(np.nan_to_num(img) * 1000, 0, 65535).astype(np.uint16)
        frame["depth_K"] = np.array(depth_K, np.float32) / 2  # intrinsics of the downsampled image (pixel centres ~)
        info.update(depth_lag_ms=1000 * (fr[1] - f["t_end"]), n_depth_used=int((frame["depth_flag"] == 1).sum()))
    return frame, info


class Shadow:
    """The policy on every control step, its targets never sent: what it would command the moment the bridge hands it
    the motors from STAND (the default pose held, so its previous action is 0 on every step), with the heading held and
    ``vx`` forward. Keeps the newest step and the last second's statistics."""

    def __init__(self, meta: dict, mjcf: str):
        self.lo, self.hi = joint_limits(mjcf, meta["joint_names"], margin=0.0)
        self.names = meta["joint_names"]
        self.fresh = Freshness(meta)
        self.heading_target, self.last, self.n = None, None, 0
        self.window = collections.deque(maxlen=50)

    def step(self, ctrl: Controller, st: dict, gravity: np.ndarray, psi: float, vx: float, meta: dict):
        now = time.monotonic()
        state, why = self.fresh(now, ctrl.t_scan, True, {})
        if self.heading_target is None:
            self.heading_target = psi
        t0 = time.monotonic()
        target, action, qloc = ctrl.step(
            st["q"],
            st["dq"],
            st["gyro"].astype(np.float32),
            gravity,
            cmd_obs(vx if state == "ok" else 0.0, 0.0, self.heading_target, psi, meta["cmd"]["heading_gain"]),
            psi,
            now,
            age_max=self.fresh.age_steps,
        )
        ms = 1000 * (time.monotonic() - t0)
        action = action.copy()  # Controller.step returns its own a_prev
        # the bridge holds the default pose: what was executed is action 0 (as robot_loop outside POLICY)
        ctrl.a_prev[:] = 0.0
        margin = np.minimum(target - self.lo, self.hi - target)  # < 0: outside the joint limits (the bridge refuses A)
        self.last = {
            "target": target,
            "action": action,
            "qloc": np.asarray(qloc, np.float32),
            "psi": psi,
            "state": state,
            "why": why,
        }
        self.window.append(
            (
                float(np.abs(action).max()),
                float(margin.min()),
                int(np.argmin(margin)),
                ms,
                float(np.abs(target - st["q"]).max()),
                bool(np.isfinite(target).all()),
            )
        )
        self.n += 1

    def summary(self) -> dict:
        w = np.array([x[:2] + (x[3], x[4]) for x in self.window]) if self.window else np.full((1, 4), np.nan)
        worst = min(self.window, key=lambda x: x[1]) if self.window else None
        return {
            "steps": self.n,
            "state": self.last["state"] if self.last else "",
            "why": self.last["why"] if self.last else "",
            "act_max": float(np.nanmax(w[:, 0])),
            "margin_min": float(np.nanmin(w[:, 1])),
            "margin_joint": self.names[worst[2]] if worst else "",
            "ms": float(np.nanmean(w[:, 2])),
            "dq_max": float(np.nanmax(w[:, 3])),
            "finite": all(x[5] for x in self.window),
        }

    def summary_text(self) -> str:
        d = self.summary()
        return (
            f"{d['steps']} steps ({d['state']}{': ' + d['why'] if d['why'] else ''}) | {d['ms']:.1f} ms | |action| max "
            f"{d['act_max']:.2f} | "
            f"targets {'finite' if d['finite'] else 'NOT FINITE'}, nearest joint limit {d['margin_min']:+.3f} rad "
            f"({d['margin_joint']}) | "
            f"largest jump from the measured pose {d['dq_max']:.2f} rad"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument(
        "--backend", default="onnxruntime", help="onrobot.runtime.Bundle backend (tensorrt[-fp32|-tf32] on the Orin)"
    )
    ap.add_argument("--threads", type=int, default=4, help="onnxruntime CPU threads")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--lidar_topic", default="/livox/lidar")
    ap.add_argument("--no_depth", action="store_true", help="LiDAR only (a check: the encoder trained with the D435)")
    ap.add_argument("--depth_res", default="480x270x60", help="D435 depth stream WxHxFPS")
    ap.add_argument(
        "--policy",
        action="store_true",
        help="shadow policy: the controller runs on every control step and "
        "its targets and lookup points are reported, never sent (no bridge: nothing reaches the motors)",
    )
    ap.add_argument(
        "--harness",
        default="",
        help="R,H: on a gantry, drop sensor returns higher than H above the stance ground "
        "within R of the pelvis (the straps), e.g. 0.7,0.8 (onrobot.robot_loop.SweepPerception.harness)",
    )
    ap.add_argument(
        "--handover",
        action="store_true",
        help="the shadow policy sees the default pose at rest (what the "
        "bridge hands over after STAND) with the real IMU and map, not the measured joints (e.g. on a gantry)",
    )
    ap.add_argument("--vx", type=float, default=0.0, help="the shadow policy's forward command [m/s] (heading held)")
    ap.add_argument(
        "--sweep_timing",
        default="",
        metavar="PATH",
        help="each LiDAR sweep's stage times (callback, odometry "
        "wait, encoder, publish) to PATH (CSV) and a line every 2 s (onrobot.robot_loop.SweepTiming)",
    )
    a = ap.parse_args()

    b = Bundle(a.bundle, a.backend, a.threads)
    m = b.meta
    ctrl = Controller(b) if a.policy else None
    perc, sink = Perception(b), MapSink(ctrl)
    shadow = Shadow(m, os.path.join(REPO, m["mjcf"])) if a.policy else None
    kin = Kinematics(os.path.join(REPO, m["mjcf"]), m["joint_names"])
    hist, link = PoseHistory(), StateLink()
    lidar = LivoxSweeps(a.lidar_topic, timing=bool(a.sweep_timing))
    depth = None
    if not a.no_depth:
        w, h, fps = (int(x) for x in a.depth_res.split("x"))
        depth = RealSenseDepth(w, h, fps)
        k = np.round(depth.K, 1).tolist() if depth.K else f"none yet ({depth.error}; retrying)"
        print(f"[perception_check] D435 depth {w}x{h} at {fps} fps, intrinsics fx fy cx cy {k}", flush=True)
    lock = threading.Lock()
    sp = SweepPerception(m, perc, sink, lock, hist, lidar, depth, kin.box_half)
    sp.harness = tuple(float(x) for x in a.harness.split(",")) if a.harness else None
    sp.timing = SweepTiming(a.sweep_timing, log="perception_check sweep timing") if a.sweep_timing else None
    streamer, stats = Streamer(a.port), Stats()
    states, states_lock = collections.deque(maxlen=100), threading.Lock()  # (t, quat, q) per step: the viewer's robot

    def tap(f: dict):
        now = time.monotonic()
        stats.add("encode_ms", 1000 * f["t_encode"])
        stats.add("age_ms", 1000 * (now - f["t_end"]))  # the sweep's end to its map: what the policy's age input sees
        stats.add("sweep_ms", 1000 * (f["t_end"] - f["t_start"]))
        with states_lock:
            near = min(
                states, key=lambda e: abs(e[0] - f["t_end"]), default=(0.0, np.array([1.0, 0, 0, 0]), np.zeros(29))
            )
        quat, q = near[1], near[2]
        frame, info = sweep_frame(f, quat, q, depth.K if depth is not None else None)
        info.update(
            t_sent=now,
            ground_ok=sp.ground_ok,
            ground_why=sp.ground_why,
            published=sink.n,
            skipped=sp.skipped,
            backend=a.backend,
            bundle=os.path.basename(os.path.normpath(a.bundle)),
        )
        if shadow is not None and shadow.last is not None:  # the policy's newest step, its lookups in this map's frame
            sh = shadow.last
            frame["qloc"] = rot2(sh["psi"] - f["psi"]) @ sh["qloc"].T
            frame["qloc"] = frame["qloc"].T.astype(np.float32)
            frame["target"], frame["action"] = sh["target"].astype(np.float32), sh["action"].astype(np.float32)
            info.update(policy=shadow.summary())
        frame["info"] = info
        streamer.push(frame)

    sp.tap = tap
    th = threading.Thread(target=sp.run, daemon=True)
    th.start()
    dt, nxt, t_log = m["control_dt"], time.monotonic(), time.monotonic()
    print(f"[perception_check] {a.bundle} ({a.backend}); viewers connect to port {a.port}", flush=True)
    while True:  # the 50 Hz state loop of robot_loop.py, without the policy: what the sweeps are placed with
        nxt += dt
        st = link.get()
        now = time.monotonic()
        if st is not None and now - st["t"] < 0.05:
            R_p, R_t = kin(st["quat"], st["q"])
            psi = heading(R_p)
            pose = np.array([0.0, 0.0, psi, 0.0])  # no position estimate: rotation-only de-skew
            hist.add(st["t"], pose, relative_attitude(R_p, R_t), psi, kin.body_boxes())
            with states_lock:
                states.append((st["t"], st["quat"].copy(), st["q"].copy()))
            if shadow is not None and sink.map is not None:
                gravity = (-R_p[2, :]).astype(np.float32)
                sst = dict(st, q=np.array(m["default_q"]), dq=np.zeros(29)) if a.handover else st
                with lock:
                    shadow.step(ctrl, sst, gravity, psi, a.vx, m)
        if now - t_log > 2.0:
            t_log = now
            enc, enc95 = stats.get("encode_ms")
            age, age95 = stats.get("age_ms")
            s_age = f"{now - st['t']:.3f} s" if st is not None else "none (is state_tap running?)"
            d = (
                "off"
                if depth is None
                else (
                    f"{now - depth.t_rx:.2f} s ago, reopened {max(depth.restarts, 0)}x"
                    + (f" (last error {depth.error})" if depth.error else "")
                )
            )
            rss = next((int(r.split()[1]) // 1024 for r in open("/proc/self/status") if r.startswith("VmRSS")), -1)
            print(
                f"[perception_check] rss {rss} MB | state {s_age} | lidar last {now - lidar.t_rx:.2f} s ago | depth "
                f"{d} | maps {sink.n} skipped "
                f"{sp.skipped} | encode {enc:.0f} ms (p95 {enc95:.0f}) | sweep end -> map {age:.0f} ms (p95 "
                f"{age95:.0f}) | "
                f"ground {'ok' if sp.ground_ok else 'NOT ok'}: {sp.ground_why} | viewers {len(streamer.clients)}",
                flush=True,
            )
            if shadow is not None:
                print(f"[perception_check] shadow policy: {shadow.summary_text()}", flush=True)
            if sp.error:
                print(f"[perception_check] perception thread died: {sp.error}", flush=True)
                return 1
        time.sleep(max(0.0, nxt - time.monotonic()))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:  # Ctrl-C: out at once (librealsense's pipeline can hang the interpreter's shutdown)
        print("[perception_check] stopped", flush=True)
        os._exit(0)
