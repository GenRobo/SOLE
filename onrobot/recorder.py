"""The recorder of a policy run (onrobot/robot_loop.py --record; onrobot/run_policy.sh starts both): its own process at
the lowest CPU priority (SCHED_IDLE, nice 19) on one core, so the policy never waits on it (robot_loop.RecordTap drops
what the recorder does not take in time). In, on 127.0.0.1:RECORD_PORT: each sweep robot_loop published (TCP, its raw
arrays: robot_loop.record_message) and each control step (UDP rows: robot_loop.STEP_FIELDS). Out:
  DIR/NNNNNN.npz  each sweep as onrobot/perception_check.py streams it (perception_check.unpack reads one):
                  LiDAR and depth points with their flags, the map (mu, S), the depth image, the robot's state and the
                  policy's lookups and targets at the sweep's end, the odometry pose (``pose``), timings in ``info``
  DIR/steps.bin   every control step (read_steps: a dict of arrays)
  DIR/meta.json   the bundle, the step row's fields, the depth camera's intrinsics
and the same frames live to a viewer on port 47300, as perception_check.py streams them.

Usage (on the robot): python3 onrobot/recorder.py --out logs/rec_RUN [--cpu 7] [--view_port 47300]
                      python3 onrobot/recorder.py --summary logs/rec_RUN
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import socket
import struct
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from onrobot.perception_check import PORT, Streamer, pack, rot2, sweep_frame
from onrobot.robot_loop import MODES, RECORD_PORT, STATUSES, STEP_FIELDS

OFF, _i = {}, 0
for _k, _n in STEP_FIELDS:
    OFF[_k], _i = slice(_i, _i + _n), _i + _n
FIXED = _i  # the step row's fixed part; the policy's lookups (K, 2) follow when it stepped


def lower_priority(cpu: int):
    """This process (and the threads it starts after) at the lowest CPU priority there is, SCHED_IDLE: it runs only on a
    core nothing else wants. On one core (-1: any); disk I/O in the idle class."""
    os.nice(19)
    try:
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    except (AttributeError, OSError) as e:
        print(f"[recorder] no SCHED_IDLE ({e}); nice 19 only", flush=True)
    if cpu >= 0:
        os.sched_setaffinity(0, {cpu})
    subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())], check=False)


def exact(sock: socket.socket, n: int) -> bytearray:
    b = bytearray(n)
    v, got = memoryview(b), 0
    while got < n:
        k = sock.recv_into(v[got:], n - got)
        if not k:
            raise ConnectionError("robot_loop closed the stream")
        got += k
    return b


def read_message(sock: socket.socket) -> dict:
    """One sweep (robot_loop.record_message) -> the dict SweepPerception.tap gave, with the sender's extras."""
    head = json.loads(exact(sock, struct.unpack("<I", exact(sock, 4))[0]))
    f = {k: v for k, v in head.items() if k != "arrays"}
    for k, dt, shape in head["arrays"]:
        dt, n = np.dtype(dt), math.prod(shape)
        f[k] = np.frombuffer(exact(sock, dt.itemsize * n), dt).reshape(shape) if n else np.zeros(shape, dt)
    f["depth_frame"] = (f.pop("depth_img"), f["depth_stamp"]) if "depth_img" in f else None
    return f


class Steps:
    """The control steps (UDP): appended to DIR/steps.bin as they come (each a 4-byte length and the row; unbuffered, so
    a killed recorder loses none), the last two seconds' kept for the frames."""

    def __init__(self, port: int, path: str):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.sock.bind(("127.0.0.1", port))
        self.out = open(path, "ab", buffering=0)
        self.lock, self.recent, self.n = threading.Lock(), collections.deque(maxlen=100), 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            data = self.sock.recv(65536)
            self.out.write(struct.pack("<I", len(data)) + data)
            with self.lock:
                self.recent.append(np.frombuffer(data, np.float64))
                self.n += 1
            if self.n % 50 == 0:  # on disk every second (a power cut loses at most that)
                os.fsync(self.out.fileno())

    def near(self, t: float):
        """The step whose state was read closest to ``t`` (None before the first)."""
        with self.lock:
            return min(self.recent, key=lambda r: abs(r[OFF["t_state"]][0] - t), default=None)


def make_frame(f: dict, step) -> dict:
    """A received sweep and the control step nearest its end -> perception_check's frame, with the odometry pose and,
    when the policy stepped, its lookups (in this map's heading frame), targets and action."""
    if step is None:
        quat, q = np.array([1.0, 0, 0, 0]), np.zeros(OFF["q"].stop - OFF["q"].start)
    else:
        quat, q = step[OFF["quat"]], step[OFF["q"]]
    frame, info = sweep_frame(f, quat, q, f.get("depth_K"))
    frame["pose"] = np.asarray(f["pose"], np.float32)
    info.update(
        bundle=f.get("bundle"),
        backend=f.get("backend"),
        ground_ok=f.get("ground_ok"),
        ground_why=f.get("ground_why"),
        skipped=f.get("skipped"),
        t_sent=f.get("t_tap"),
        published=f.get("rec_sent", 0) + f.get("rec_dropped", 0) + 1,
        rec_sent=f.get("rec_sent"),
        rec_dropped=f.get("rec_dropped"),
        source="robot_loop.py --record",
    )
    if step is not None:
        info.update(
            mode=MODES[int(step[OFF["mode"]][0])],
            status=STATUSES[int(step[OFF["status"]][0])],
            vx=float(step[OFF["vx"]][0]),
        )
        if len(step) > FIXED:
            qloc = step[FIXED:].reshape(-1, 2)
            frame["qloc"] = (rot2(float(step[OFF["psi"]][0]) - f["psi"]) @ qloc.T).T.astype(np.float32)
            frame["target"], frame["action"] = (
                step[OFF["target"]].astype(np.float32),
                step[OFF["action"]].astype(np.float32),
            )
    frame["info"] = info
    return frame


def read_steps(path: str) -> dict:
    """DIR/steps.bin (or DIR) -> {field: (n,) or (n, size) array} (robot_loop.STEP_FIELDS) and ``qloc`` (n, K, 2), NaN
    where the policy did not step; ``mode`` and ``status`` index MODES and STATUSES."""
    path = os.path.join(path, "steps.bin") if os.path.isdir(path) else path
    raw, rows, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(raw):
        k = struct.unpack_from("<I", raw, i)[0]
        if i + 4 + k > len(raw):
            break  # the last row cut short
        rows.append(np.frombuffer(raw, np.float64, k // 8, i + 4))
        i += 4 + k
    R = np.full((len(rows), max((len(r) for r in rows), default=FIXED)), np.nan)
    for j, r in enumerate(rows):
        R[j, : len(r)] = r
    out = {k: R[:, s][:, 0] if s.stop - s.start == 1 else R[:, s] for k, s in OFF.items()}
    out["qloc"] = R[:, FIXED:].reshape(len(R), -1, 2)
    return out


def summary(d: str):
    sweeps = sorted(glob.glob(os.path.join(d, "*.npz")))
    st = read_steps(d)
    print(f"{d}: {len(sweeps)} sweeps, {len(st['t'])} control steps")
    if len(st["t"]) > 1:
        t = st["t"]
        gaps = 1000 * np.diff(t)
        modes = {m: int((st["mode"] == i).sum()) for i, m in enumerate(MODES) if (st["mode"] == i).any()}
        print(
            f"  steps: {t[-1] - t[0]:.1f} s, {len(t) / (t[-1] - t[0]):.1f} Hz, gap ms p50/p99/max "
            f"{np.percentile(gaps, 50):.1f}/"
            f"{np.percentile(gaps, 99):.1f}/{gaps.max():.1f} | step ms p50/max "
            f"{np.nanpercentile(st['step_ms'], 50):.2f}/"
            f"{np.nanmax(st['step_ms']):.2f} | modes {modes}"
        )
    sweeps = [s for s in sweeps if os.path.getsize(s) > 0]  # frames a power cut left empty (before the fsync)
    if sweeps:
        info = [json.loads(str(np.load(s)["info"])) for s in (sweeps[0], sweeps[-1])]
        span = info[1]["t_end"] - info[0]["t_end"]
        print(
            f"  sweeps: {span:.1f} s, {(len(sweeps) - 1) / max(span, 1e-9):.1f} Hz; robot_loop sent "
            f"{info[1].get('rec_sent')} "
            f"dropped {info[1].get('rec_dropped')}; {sum(os.path.getsize(s) for s in sweeps) / 1e6:.0f} MB"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="the run's directory (made if missing)")
    ap.add_argument(
        "--port", type=int, default=RECORD_PORT, help="robot_loop.py --record's port (TCP sweeps, UDP steps)"
    )
    ap.add_argument("--view_port", type=int, default=PORT, help="the live stream's port (0: none)")
    ap.add_argument("--cpu", type=int, default=(os.cpu_count() or 1) - 1, help="the core it runs on (-1: any)")
    ap.add_argument("--summary", help="print a recorded run's counts and timing instead")
    a = ap.parse_args()
    if a.summary:
        return summary(a.summary)
    if not a.out:
        ap.error("--out or --summary")
    lower_priority(a.cpu)  # before any thread starts: they take it on
    os.makedirs(a.out, exist_ok=True)
    steps = Steps(a.port, os.path.join(a.out, "steps.bin"))
    streamer = Streamer(a.view_port) if a.view_port else None
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.port))
    srv.listen(1)
    n, t_log, mb = len(glob.glob(os.path.join(a.out, "*.npz"))), time.monotonic(), 0.0
    print(
        f"[recorder] {a.out}: waiting for robot_loop.py --record on 127.0.0.1:{a.port} (core {a.cpu}, SCHED_IDLE)"
        + (f"; viewers on port {a.view_port}" if streamer else ""),
        flush=True,
    )
    while True:
        c, _ = srv.accept()
        print("[recorder] robot_loop connected", flush=True)
        try:
            while True:
                f = read_message(c)
                if not os.path.exists(os.path.join(a.out, "meta.json")):
                    with open(os.path.join(a.out, "meta.json"), "w") as o:
                        json.dump(
                            {
                                "bundle": f.get("bundle"),
                                "depth_K": f.get("depth_K"),
                                "step_fields": STEP_FIELDS,
                                "step_fixed": FIXED,
                                "modes": MODES,
                                "statuses": STATUSES,
                                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                            },
                            o,
                            indent=1,
                        )
                frame = make_frame(f, steps.near(f["t_end"]))
                data = pack(frame)[4:]
                path = os.path.join(a.out, f"{n:06d}.npz")
                with open(path + ".tmp", "wb") as o:  # on disk before it is renamed: a robot that loses power right
                    o.write(data)  # after a run would leave its last frames empty
                    o.flush()
                    os.fsync(o.fileno())
                os.replace(path + ".tmp", path)
                n, mb = n + 1, mb + len(data) / 1e6
                if streamer is not None:
                    streamer.push(frame)
                if time.monotonic() - t_log > 10.0:
                    t_log = time.monotonic()
                    print(
                        f"[recorder] {n} sweeps ({mb:.0f} MB this session), {steps.n} steps | robot_loop sent "
                        f"{f.get('rec_sent')} "
                        f"dropped {f.get('rec_dropped')} | viewers {len(streamer.clients) if streamer else 0}",
                        flush=True,
                    )
        except (ConnectionError, OSError) as e:
            print(f"[recorder] robot_loop left ({e}); {n} sweeps, {steps.n} steps so far", flush=True)
            c.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("[recorder] stopped", flush=True)
