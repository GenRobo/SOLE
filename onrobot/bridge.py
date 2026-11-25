"""The G1 low-level bridge: its own process between Unitree's DDS (rt/lowstate, rt/lowcmd at 500 Hz) and the policy
process (onrobot/robot_loop.py, localhost UDP), with a watchdog that owns the motors. If the policy process stalls, dies
or sends something unsafe, the bridge drops the robot into damping on its own; nothing the policy process does can keep
the motors stiff without fresh, sane targets.

States (the wireless remote drives them):
  DAMP    kp = 0, light damping: the start state and where every fault lands (L1 + L2 from any state)
  STAND   start (a new press, the torso within MAX_TILT): joints move from where they are to the policy's default pose
          over STAND_S, then hold
  POLICY  A (a new press) while standing and the policy is streaming finite targets inside the joint limits (it is at
          rest in its trained regime): from then on its targets go to the motors as in training, past the limits too
          (held where the PD torque saturates anyway); B goes back to STAND (a target fault on the same tick damps)
Faults -> DAMP: targets older than STALE_S (by the policy's own stamp), torso tilt beyond MAX_TILT, a non-finite value
anywhere, an IMU quaternion that is not a unit one, lowstate older than STALE_S. Leaving DAMP needs start again.

The robot's state comes from onrobot/state_tap -m (C++) over UDP; onrobot/run_policy.sh starts all of it. Usage on the
robot (development mode: L2 + R2 on the remote; any sport mode left is released by the bridge):
  onrobot/state_tap/build/state_tap eth0 -m 127.0.0.1:47212 &
  python onrobot/bridge.py deploy/sole_g1 --iface eth0 [--dry]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import struct
import threading
import time

import numpy as np

N = 29
STATE_PORT, TARGET_PORT = 47210, 47211  # bridge -> policy (state), policy -> bridge (targets), on 127.0.0.1
TAP_PORT = 47212  # onrobot/state_tap -m -> bridge (the robot's state, mode_machine in the last byte)
DT = 0.002  # [s] lowcmd period
STALE_S = 0.06  # [s] three control steps without a target: damping
MAX_TILT = math.radians(60)
QUAT_TOL = 0.1  # |quat|^2 further from 1 is no attitude (a zero quaternion read as upright)
STAND_S = 3.0
DAMP_KD = 3.0
STAND_KP_SCALE = 1.0
EXIT_DAMP_S = 0.5  # [s] damping sent when the bridge is stopped

# state packet: t, q, dq, tau, quat (w x y z), gyro, acc, buttons, lx ly rx ry, mode
STATE_FMT = f"<d{N}f{N}f{N}f4f3f3fH4fB"
# target packet: seq, t (the policy's clock when computed), q target
TARGET_FMT = f"<Id{N}f"

# remote buttons (unitree_rl_gym deploy_real remote_controller.KeyMap)
R1, L1, START, SELECT, R2, L2, F1, F2, A, B, X, Y, UP, RIGHT, DOWN, LEFT = range(16)


def parse_remote(data: bytes) -> tuple[int, tuple[float, float, float, float]]:
    """lowstate.wireless_remote (40 bytes) -> button bits, (lx, ly, rx, ry)."""
    keys = struct.unpack("<H", bytes(data[2:4]))[0]
    lx, rx, ry = (struct.unpack("<f", bytes(data[a : a + 4]))[0] for a in (4, 8, 12))
    ly = struct.unpack("<f", bytes(data[20:24]))[0]
    return keys, (lx, ly, rx, ry)


def pressed(keys: int, *b: int) -> bool:
    return all(keys >> k & 1 for k in b)


def tilt(quat) -> float:
    """Angle between the pelvis's z axis and up."""
    w, x, y, z = quat
    return math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))


class Watchdog:
    """The bridge's state machine, free of I/O (tested by onrobot/test_bridge.py): each 2 ms tick takes the robot's
    state, the remote and the newest policy target, and returns the motor command (q, kp, kd) and the state. Every
    command is finite; damping and standing ones inside the joint limits, the policy's within ``t_lo`` .. ``t_hi``."""

    def __init__(self, meta: dict, q_lo: np.ndarray, q_hi: np.ndarray):
        self.q0 = np.clip(np.array(meta["default_q"]), q_lo, q_hi)
        self.kp, self.kd = np.array(meta["kp"]), np.array(meta["kd"])
        self.lo, self.hi = q_lo, q_hi
        # The policy's targets go out as trained. Its action head is unbounded, and training and the MuJoCo sim2sim
        # apply targets past the joint limits, clipping only the PD torque at the motor's effort: a quarter of a
        # policy's steps can be past a limit (ankle pitch up to 1.1 rad), and faulting on the limits would damp the
        # robot within its first strides. Targets are held within effort / kp past the limits, where the torque on a
        # joint inside its range saturates anyway; the limits only gate A (the handover, at rest)
        band = np.array(meta["effort"]) / self.kp
        self.t_lo, self.t_hi = q_lo - band, q_hi + band
        self.mode, self.why = "DAMP", "start"
        self.t_mode, self.q_from = 0.0, self.q0.copy()
        self.q_ok = self.q0.copy()  # the last finite measured pose, inside the limits: what damping commands
        self.keys = 0  # the last tick's buttons: start acts on a new press

    def _set(self, mode: str, now: float, why: str = ""):
        self.mode, self.t_mode, self.q_from, self.why = mode, now, self.q_ok.copy(), why

    def sane(self, target: np.ndarray | None) -> bool:
        return target is not None and bool(np.isfinite(target).all())

    def inside(self, target: np.ndarray) -> bool:
        return bool((target >= self.lo).all() and (target <= self.hi).all())

    def tick(
        self, now: float, q: np.ndarray, quat, keys: int, state_age: float, target: np.ndarray | None, target_age: float
    ):
        bad = not (np.isfinite(q).all() and np.isfinite(quat).all()) or abs(float(np.dot(quat, quat)) - 1.0) > QUAT_TOL
        if not bad:
            self.q_ok = np.clip(q, self.lo, self.hi)
        # the target is judged before any change of state, so the tick that enters POLICY never sends a NaN target
        sane = self.sane(target)
        # start leaves DAMP on a new press with the torso upright: a start held through a fault (or with the robot on
        # its side) must not stand it up again
        start = pressed(keys, START) and not pressed(self.keys, START)
        # A acts on a new press too: held through the stand-up it would hand over the moment the stand-up ended, and
        # after B with A still held it would go back to POLICY STAND_S later
        hand_over = pressed(keys, A) and not pressed(self.keys, A)
        self.keys = keys
        if pressed(keys, L1, L2) or bad or state_age > STALE_S:
            if self.mode != "DAMP":
                self._set("DAMP", now, "e-stop" if pressed(keys, L1, L2) else "bad state" if bad else "stale lowstate")
        elif self.mode != "DAMP" and tilt(quat) > MAX_TILT:
            self._set("DAMP", now, f"tilt {math.degrees(tilt(quat)):.0f} deg")
        elif self.mode == "DAMP" and start and tilt(quat) <= MAX_TILT:
            self._set("STAND", now)
        elif (
            self.mode == "STAND"
            and hand_over
            and now - self.t_mode > STAND_S
            and target is not None
            and target_age < STALE_S
        ):
            # else it keeps standing: targets not fit to take over (in the hanging pose the policy's targets fall
            # outside the limits; from the default pose they are inside)
            if sane and self.inside(target):
                self._set("POLICY", now)
        elif self.mode == "POLICY":  # faults before B: a fault on the tick B is pressed damps
            if target is None or target_age > STALE_S:
                self._set("DAMP", now, f"stale target ({1000 * target_age:.0f} ms)")
            elif not sane:
                self._set("DAMP", now, "non-finite target")
            elif pressed(keys, B):
                self._set("STAND", now, "B")  # ease back to the default pose
        if self.mode == "DAMP":  # kp = 0 does not make a NaN position command valid: the last finite pose
            return self.q_ok.copy(), np.zeros(N), np.full(N, DAMP_KD)
        if self.mode == "STAND":
            s = min(1.0, (now - self.t_mode) / STAND_S)
            s = s * s * (3 - 2 * s)
            return self.q_from + s * (self.q0 - self.q_from), self.kp * STAND_KP_SCALE, self.kd
        return np.clip(target, self.t_lo, self.t_hi), self.kp, self.kd


class Bridge:
    """The robot's state comes from onrobot/state_tap (C++, ``-m``) over UDP on TAP_PORT; the bridge publishes
    rt/lowcmd. (A Python DDS subscriber decoded only ~766 of the robot's 1000 lowstate messages a second, and the state
    it acted on and forwarded to the policy as proprioception lagged the robot by ~110 ms.) ``dry``: commands go to
    rt/lowcmd_dry (nothing reads it) and Unitree's mode is left alone: the whole chain and the remote's state changes
    without touching the motors."""

    def __init__(self, meta: dict, iface: str, q_lo: np.ndarray, q_hi: np.ndarray, dry: bool = False):
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        ChannelFactoryInitialize(0, iface)
        if not dry:
            msc = MotionSwitcherClient()
            msc.SetTimeout(5.0)
            msc.Init()
            status, res = msc.CheckMode()
            while res["name"]:  # release sport mode (Unitree's own controller) before taking the motors
                msc.ReleaseMode()
                time.sleep(1.0)
                status, res = msc.CheckMode()
        self.wd = Watchdog(meta, q_lo, q_hi)
        self.lock = threading.Lock()
        self.state, self.t_state = None, 0.0
        self.target, self.t_target, self.seq = None, -math.inf, -1
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.inp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.inp.bind(("127.0.0.1", TARGET_PORT))
        self.inp.settimeout(0.5)
        self.tap = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.tap.bind(("127.0.0.1", TAP_PORT))
        self.tap.settimeout(0.5)
        self.crc, self.cmd = CRC(), unitree_hg_msg_dds__LowCmd_()
        self.pub = ChannelPublisher("rt/lowcmd_dry" if dry else "rt/lowcmd", LowCmd_)
        self.pub.Init()
        threading.Thread(target=self._states, daemon=True).start()
        threading.Thread(target=self._targets, daemon=True).start()

    def _states(self):
        size = struct.calcsize(STATE_FMT)
        while True:
            try:
                data = self.tap.recv(4096)
            except socket.timeout:  # noqa: UP041  (Python 3.8 on the robot: not yet TimeoutError)
                continue
            if len(data) == size:
                self.take(struct.unpack(STATE_FMT, data))

    def take(self, v: tuple):
        """One state_tap packet (STATE_FMT, its last byte mode_machine): kept for the watchdog and forwarded to the
        policy process with the bridge's mode, stamped with the tap's receive time (the same monotonic clock)."""
        t = v[0]
        q, dq, tau = np.array(v[1 : 1 + N]), np.array(v[1 + N : 1 + 2 * N]), np.array(v[1 + 2 * N : 1 + 3 * N])
        quat, gyro, acc = (
            np.array(v[1 + 3 * N : 5 + 3 * N]),
            np.array(v[5 + 3 * N : 8 + 3 * N]),
            np.array(v[8 + 3 * N : 11 + 3 * N]),
        )
        keys, sticks, mm = v[11 + 3 * N], v[12 + 3 * N : 16 + 3 * N], v[16 + 3 * N]
        with self.lock:
            self.state, self.t_state = (q, dq, tau, quat, gyro, acc, keys, sticks, mm), t
        mode = ("DAMP", "STAND", "POLICY").index(self.wd.mode)
        self.out.sendto(
            struct.pack(STATE_FMT, t, *q, *dq, *tau, *quat, *gyro, *acc, keys, *sticks, mode), ("127.0.0.1", STATE_PORT)
        )

    def _targets(self):
        while True:
            try:
                data = self.inp.recv(4096)
            except socket.timeout:  # noqa: UP041  (Python 3.8 on the robot: not yet TimeoutError)
                continue
            if len(data) != struct.calcsize(TARGET_FMT):
                continue
            seq, t, *q = struct.unpack(TARGET_FMT, data)
            # a target is ordered and aged by its own stamp (the policy process's monotonic clock, the same as ours on
            # this machine): one that waited in the socket is not fresh, and a restarted policy process (seq from 1) is
            # taken at once
            with self.lock:
                if self.t_target < t <= time.monotonic():
                    self.target, self.t_target, self.seq = np.array(q), t, seq

    def run(self):
        last_mode, nxt = None, time.monotonic()
        t_log, n, age_s, age_t = time.monotonic(), 0, 0.0, 0.0  # the status line: command rate, oldest state / target
        while True:
            nxt += DT
            now = time.monotonic()
            with self.lock:
                st, ts, tgt, tt = self.state, self.t_state, self.target, self.t_target
            if now - t_log > 5.0:
                print(
                    f"[bridge {now:.3f}] {self.wd.mode}: {n / (now - t_log):.0f} commands/s, oldest state "
                    f"{1000 * age_s:.1f} ms, "
                    f"oldest target {1000 * age_t:.0f} ms"
                    + ("" if st is not None else ", NO STATE (is state_tap -m running?)"),
                    flush=True,
                )
                t_log, n, age_s, age_t = now, 0, 0.0, 0.0
            if st is not None:
                n += 1
                age_s = max(age_s, now - ts)
                if tgt is not None:
                    age_t = max(age_t, now - tt)
                q, _, _, quat, *_rest = st
                keys, mm = st[6], st[8]
                qc, kp, kd = self.wd.tick(now, q, quat, keys, now - ts, tgt, now - tt if tgt is not None else math.inf)
                self.cmd.mode_pr, self.cmd.mode_machine = 0, mm
                for i in range(N):
                    c = self.cmd.motor_cmd[i]
                    c.mode, c.q, c.dq, c.kp, c.kd, c.tau = 1, float(qc[i]), 0.0, float(kp[i]), float(kd[i]), 0.0
                self.cmd.crc = self.crc.Crc(self.cmd)
                self.pub.Write(self.cmd)
                if self.wd.mode != last_mode:
                    print(f"[bridge {now:.3f}] {last_mode} -> {self.wd.mode} {self.wd.why}", flush=True)
                    last_mode = self.wd.mode
            time.sleep(max(0.0, nxt - time.monotonic()))

    def damp_out(self, seconds: float = EXIT_DAMP_S):
        """On the way out (Ctrl-C, SIGTERM): damping commands for ``seconds``, so the motors are not left on the last
        stiff command when lowcmd stops."""
        t_end, nxt = time.monotonic() + seconds, time.monotonic()
        while time.monotonic() < t_end:
            nxt += DT
            with self.lock:
                st = self.state
            if st is not None:
                self.cmd.mode_pr, self.cmd.mode_machine = 0, st[8]
                for i in range(N):
                    c = self.cmd.motor_cmd[i]
                    c.mode, c.q, c.dq, c.kp, c.kd, c.tau = 1, float(self.wd.q_ok[i]), 0.0, 0.0, DAMP_KD, 0.0
                self.cmd.crc = self.crc.Crc(self.cmd)
                self.pub.Write(self.cmd)
            time.sleep(max(0.0, nxt - time.monotonic()))
        print("[bridge] exit: damping sent", flush=True)


def joint_limits(mjcf: str, names: list[str], margin: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    import mujoco

    m = mujoco.MjModel.from_xml_path(mjcf)
    r = np.array([m.jnt_range[m.joint(j).id] for j in names])
    return r[:, 0] - margin, r[:, 1] + margin


def _interrupt(*_):
    raise KeyboardInterrupt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--iface", default="eth0", help="the network interface to the robot's DDS")
    ap.add_argument(
        "--dry", action="store_true", help="publish to rt/lowcmd_dry and leave Unitree's mode alone (no motor sees it)"
    )
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.bundle, "meta.json")))
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lo, hi = joint_limits(os.path.join(repo, meta["mjcf"]), meta["joint_names"])
    bridge = Bridge(meta, a.iface, lo, hi, a.dry)
    for sig in (signal.SIGTERM, signal.SIGHUP):  # a kill or a closed terminal: damping on the way out, like Ctrl-C
        signal.signal(sig, _interrupt)
    try:
        bridge.run()
    except KeyboardInterrupt:
        bridge.damp_out()
    except BaseException:  # whatever ends the loop: damping first
        bridge.damp_out()
        raise


if __name__ == "__main__":
    main()
