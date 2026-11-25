"""Checks of the bridge's watchdog (onrobot.bridge.Watchdog) without a robot: the remote's sequence into the policy,
every fault dropping the motors into damping, every command finite and inside the joint limits; and the bridge taking
a lowstate message the moment its subscriber starts (unitree_sdk2py stood in for).

Usage: python -m pytest onrobot/test_bridge.py
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import socket
import struct
import sys
import time
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from onrobot import bridge
from onrobot.bridge import DAMP_KD, L1, L2, STALE_S, STAND_S, START, A, B, N, Watchdog

UP = np.array([1.0, 0.0, 0.0, 0.0])
# targets held within effort / kp = 0.5 rad past the limits
META = {"default_q": [0.1] * N, "kp": [100.0] * N, "kd": [2.0] * N, "effort": [50.0] * N}
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE = os.environ.get("SOLE_BUNDLE", os.path.join(REPO, "deploy", "sole_g1"))  # a real export with its parity cases


def key(*b: int) -> int:
    return sum(1 << k for k in b)


def to_policy(wd: Watchdog, q: np.ndarray, tgt: np.ndarray) -> float:
    """start, wait out the stand-up, A: the time the policy took over."""
    wd.tick(0.0, q, UP, key(START), 0.0, None, math.inf)
    assert wd.mode == "STAND"
    wd.tick(1.0, q, UP, key(A), 0.0, tgt, 0.0)
    assert wd.mode == "STAND", "A before the stand-up finished"
    wd.tick(1.1, q, UP, 0, 0.0, tgt, 0.0)  # released: A acts on a new press
    t = STAND_S + 0.1
    wd.tick(t, q, UP, key(A), 0.0, tgt, 0.0)
    assert wd.mode == "POLICY"
    return t


def watchdog() -> Watchdog:
    return Watchdog(META, np.full(N, -1.0), np.full(N, 1.0))


def valid(wd: Watchdog, qc: np.ndarray) -> bool:
    """Finite; inside the joint limits, or for the policy's targets within the band past them."""
    lo, hi = (wd.t_lo, wd.t_hi) if wd.mode == "POLICY" else (wd.lo, wd.hi)
    return bool(np.isfinite(qc).all() and (qc >= lo).all() and (qc <= hi).all())


def test_sequence():
    wd, q, tgt = watchdog(), np.zeros(N), np.full(N, 0.2)
    qc, kp, kd = wd.tick(0.0, q, UP, 0, 0.0, tgt, 0.0)
    assert wd.mode == "DAMP" and (kp == 0).all() and (kd == DAMP_KD).all(), "starts limp"
    wd.tick(0.0, q, UP, key(START), 0.0, None, math.inf)
    qc, _, _ = wd.tick(STAND_S / 2, q, UP, 0, 0.0, None, math.inf)
    assert np.allclose(qc, 0.05), "halfway through the stand-up (smoothstep)"
    qc, kp, _ = wd.tick(STAND_S + 0.01, q, UP, 0, 0.0, None, math.inf)
    assert np.allclose(qc, 0.1) and (kp == 100).all(), "stands at the default pose"
    t = to_policy(watchdog(), q, tgt)
    wd = watchdog()
    to_policy(wd, q, tgt)
    qc, kp, _ = wd.tick(t + 0.002, q, UP, 0, 0.0, tgt, 0.001)
    assert np.allclose(qc, 0.2) and wd.mode == "POLICY", "forwards the policy's targets"
    wd.tick(t + 0.004, q, UP, key(B), 0.0, tgt, 0.001)
    assert wd.mode == "STAND", "B: back to standing"
    print("sequence ok: limp -> stand-up -> policy -> stand")


def test_faults():
    q, tgt = np.zeros(N), np.full(N, 0.2)
    cases = {
        "stale target": lambda wd, t: wd.tick(t, q, UP, 0, 0.0, tgt, STALE_S + 0.001),
        "policy process gone": lambda wd, t: wd.tick(t, q, UP, 0, 0.0, None, math.inf),
        "stale lowstate": lambda wd, t: wd.tick(t, q, UP, 0, STALE_S + 0.001, tgt, 0.0),
        "tilt": lambda wd, t: wd.tick(
            t, q, np.array([math.cos(0.6), math.sin(0.6), 0, 0]), 0, 0.0, tgt, 0.0
        ),  # 69 deg roll
        "e-stop": lambda wd, t: wd.tick(t, q, UP, key(L1, L2), 0.0, tgt, 0.0),
        "NaN target": lambda wd, t: wd.tick(t, q, UP, 0, 0.0, np.full(N, np.nan), 0.0),
        "NaN state": lambda wd, t: wd.tick(t, np.full(N, np.nan), UP, 0, 0.0, tgt, 0.0),
    }
    for name, fault in cases.items():
        wd = watchdog()
        t = to_policy(wd, q, tgt)
        _, kp, _ = fault(wd, t + 0.002)
        assert wd.mode == "DAMP" and (kp == 0).all(), name
        wd.tick(t + 0.004, q, UP, key(A), 0.0, tgt, 0.0)
        assert wd.mode == "DAMP", f"{name}: A alone must not leave damping"
    wd = watchdog()
    wd.tick(0.0, q, UP, key(START), 0.0, None, math.inf)
    wd.tick(0.5, q, UP, key(L1, L2), 0.0, None, math.inf)
    assert wd.mode == "DAMP", "e-stop while standing up"
    print("faults ok:", ", ".join(cases), "-> damping, and only start leaves it")


def test_bad_target_not_taken():
    """A with a fresh NaN or out-of-limit target keeps the robot standing: the tick that would enter POLICY never sends
    that target with the policy's gains."""
    q = np.zeros(N)
    for name, bad in (("NaN", np.full(N, np.nan)), ("beyond a limit", np.where(np.arange(N) == 3, 1.3, 0.2))):
        wd = watchdog()
        wd.tick(0.0, q, UP, key(START), 0.0, None, math.inf)
        qc, kp, _ = wd.tick(STAND_S + 0.1, q, UP, key(A), 0.0, bad, 0.0)
        assert wd.mode == "STAND" and valid(wd, qc) and np.allclose(qc, 0.1), f"{name} target: still standing"
        qc, _, _ = wd.tick(STAND_S + 0.2, q, UP, key(A), 0.0, np.full(N, 0.2), 0.0)
        assert wd.mode == "STAND", f"{name} target: A still held, a sane target now: no hand-over without a new press"
        wd.tick(STAND_S + 0.3, q, UP, 0, 0.0, np.full(N, 0.2), 0.0)
        qc, _, _ = wd.tick(STAND_S + 0.4, q, UP, key(A), 0.0, np.full(N, 0.2), 0.0)
        assert wd.mode == "POLICY" and np.allclose(qc, 0.2), f"{name} target: a new press with a sane one takes over"
    print("bad targets ok: A with a NaN or out-of-limit target keeps standing; a new press with a sane one takes over")


def test_targets_past_limits():
    """In POLICY a target past a joint limit goes out as in training (its PD torque clipped by the motor), held within
    effort / kp past the limit, where the torque saturates anyway."""
    q = np.zeros(N)
    past = np.where(np.arange(N) == 3, 1.3, 0.2)  # limit 1.0, band to 1.5
    wd = watchdog()
    t = to_policy(wd, q, np.full(N, 0.2))
    qc, kp, _ = wd.tick(t + 0.002, q, UP, 0, 0.0, past, 0.0)
    assert wd.mode == "POLICY" and np.allclose(qc, past) and (kp == 100).all(), "0.3 rad past a limit: sent as it is"
    qc, _, _ = wd.tick(t + 0.004, q, UP, 0, 0.0, np.where(np.arange(N) == 3, -40.0, 0.2), 0.0)
    assert wd.mode == "POLICY" and qc[3] == -1.5 and valid(wd, qc), "far past: held at the band (-1 - 50 / 100)"
    print("targets past the limits ok: sent as trained, held within effort / kp past them")


def test_rollout_targets_not_damped():
    """The exported policy's own rollouts (parity_cases.npz: terrain at 0.7 m/s) through the watchdog with the robot's
    joint limits: no damping, every target sent unchanged (a fault on the joint limits would damp them within 0.7 s)."""
    if not os.path.exists(os.path.join(BUNDLE, "parity_cases.npz")):
        raise unittest.SkipTest(f"no {BUNDLE}")
    m = json.load(open(os.path.join(BUNDLE, "meta.json")))
    lo, hi = bridge.joint_limits(os.path.join(REPO, m["mjcf"]), m["joint_names"])
    tgt = (
        np.array(m["default_q"])
        + np.array(m["action_scale"]) * np.load(os.path.join(BUNDLE, "parity_cases.npz"))["pol_action"]
    )
    wd = Watchdog(m, lo, hi)
    t = to_policy(wd, wd.q0, wd.q0)  # handed over at rest
    past = 0
    for i, x in enumerate(tgt):
        qc, _, _ = wd.tick(t + 0.002 * (i + 1), wd.q0, UP, 0, 0.0, x, 0.0)
        assert wd.mode == "POLICY" and np.array_equal(qc, x), (i, wd.why)
        past += bool(((x < lo) | (x > hi)).any())
    print(f"rollout targets ok: {len(tgt)} steps ({past} past a joint limit) sent unchanged, no damping")


def test_start_upright_new_press():
    """Start needs a new press with the torso upright: held with the robot on its side (70 deg roll) it must not stand
    the robot up, nor leave a fault while held."""
    q, side = np.zeros(N), np.array([math.cos(math.radians(35)), math.sin(math.radians(35)), 0, 0])
    wd = watchdog()
    for i in range(10):
        _, kp, _ = wd.tick(0.002 * i, q, side, key(START), 0.0, None, math.inf)
        assert wd.mode == "DAMP" and (kp == 0).all(), "start held at 70 deg roll"
    wd.tick(0.03, q, UP, key(START), 0.0, None, math.inf)
    assert wd.mode == "DAMP", "upright again with start still held: no new press"
    wd.tick(0.032, q, UP, 0, 0.0, None, math.inf)
    wd.tick(0.034, q, UP, key(START), 0.0, None, math.inf)
    assert wd.mode == "STAND", "a new press, upright"
    wd.tick(0.036, q, UP, key(START, L1, L2), 0.0, None, math.inf)
    wd.tick(0.038, q, UP, key(START), 0.0, None, math.inf)
    assert wd.mode == "DAMP", "the e-stop let go with start held: still damping"
    wd = watchdog()
    _, kp, _ = wd.tick(0.0, q, np.zeros(4), key(START), 0.0, None, math.inf)
    assert wd.mode == "DAMP" and (kp == 0).all(), "a zero quaternion is no attitude (it read as upright)"
    print("start ok: refused on the robot's side, held start or a zero quaternion; a new upright press stands")


def test_a_new_press():
    """A acts on a new press only, as start does: held through the stand-up it never hands over, and after B with A
    still held the robot stays standing."""
    q, tgt = np.zeros(N), np.full(N, 0.2)
    wd = watchdog()
    wd.tick(0.0, q, UP, key(START), 0.0, None, math.inf)
    for i in range(1, 2500):  # A held from 0.5 s, past the end of the stand-up
        wd.tick(0.002 * i, q, UP, key(A) if 0.002 * i > 0.5 else 0, 0.0, tgt, 0.001)
        assert wd.mode == "STAND", f"A held since 0.5 s: no hand-over (t {0.002 * i:.3f} s)"
    t = 0.002 * 2500
    wd.tick(t, q, UP, 0, 0.0, tgt, 0.001)
    wd.tick(t + 0.002, q, UP, key(A), 0.0, tgt, 0.001)
    assert wd.mode == "POLICY", "a new press after the stand-up hands over"
    wd.tick(t + 0.004, q, UP, key(A, B), 0.0, tgt, 0.001)
    assert wd.mode == "STAND", "B with A still held: back to standing"
    for i in range(1, 2500):
        wd.tick(t + 0.004 + 0.002 * i, q, UP, key(A), 0.0, tgt, 0.001)
        assert wd.mode == "STAND", "A still held after B: it stays standing"
    print("A ok: held A never hands over; a new press after the stand-up does; B with A held stays standing")


def test_fault_beats_b():
    """A target fault on the tick B is pressed damps (B alone eases back to standing)."""
    q, good = np.zeros(N), np.full(N, 0.2)
    for name, tgt, age in (
        ("stale", good, STALE_S + 0.001),
        ("NaN", np.full(N, np.nan), 0.0),
        ("gone", None, math.inf),
    ):
        wd = watchdog()
        t = to_policy(wd, q, good)
        _, kp, _ = wd.tick(t + 0.002, q, UP, key(B), 0.0, tgt, age)
        assert wd.mode == "DAMP" and (kp == 0).all(), name
    wd = watchdog()
    t = to_policy(wd, q, good)
    wd.tick(t + 0.002, q, UP, key(B), 0.0, good, 0.0)
    assert wd.mode == "STAND", "B with fresh, sane targets"
    print("B ok: a target fault on the same tick damps; B alone eases back to standing")


def test_damping_commands_finite():
    """A NaN measurement drops into damping, which commands the last finite pose (inside the limits), not the NaN."""
    wd, tgt = watchdog(), np.full(N, 0.2)
    t = to_policy(wd, np.full(N, 0.3), tgt)
    qc, kp, kd = wd.tick(t + 0.002, np.where(np.arange(N) == 5, np.nan, 0.4), UP, 0, 0.0, tgt, 0.0)
    assert wd.mode == "DAMP" and np.allclose(qc, 0.3) and (kp == 0).all() and (kd == DAMP_KD).all(), (
        "the last finite pose"
    )
    qc, _, _ = watchdog().tick(0.0, np.full(N, np.inf), UP, 0, 0.0, None, math.inf)
    assert np.allclose(qc, 0.1), "no finite measurement yet: the default pose"
    qc, _, _ = watchdog().tick(0.0, np.full(N, 1.3), UP, 0, 0.0, None, math.inf)
    assert np.allclose(qc, 1.0), "a measurement beyond the limits: clipped into them"
    print("damping ok: finite commands inside the limits whatever the measurement")


def test_fuzz():
    """Random presses, ages, tilts, NaNs and out-of-limit values: every command finite and inside the limits."""
    rng = np.random.default_rng(0)
    wd, t, seen = watchdog(), 0.0, set()
    presses = [0, key(START), key(A), key(B), key(L1, L2)]
    for _ in range(20000):
        t += STAND_S if rng.random() < 0.01 else 0.002
        q = rng.uniform(-1.2, 1.2, N)
        if rng.random() < 0.03:
            q[rng.integers(N)] = np.nan
        tgt = rng.uniform(-0.9, 0.9, N)
        if rng.random() < 0.05:
            tgt[rng.integers(N)] = (np.nan, np.inf, 1.5, -1.5)[rng.integers(4)]
        tgt = None if rng.random() < 0.02 else tgt
        quat = UP if rng.random() > 0.01 else np.array([math.cos(0.6), math.sin(0.6), 0, 0])
        keys = presses[rng.choice(5, p=[0.6, 0.15, 0.2, 0.04, 0.01])]
        age = math.inf if tgt is None else (0.001 if rng.random() > 0.02 else STALE_S + 0.01)
        qc, kp, kd = wd.tick(t, q, quat, keys, 0.0 if rng.random() > 0.01 else 1.0, tgt, age)
        assert valid(wd, qc) and np.isfinite(kp).all() and np.isfinite(kd).all(), (wd.mode, qc)
        seen.add(wd.mode)
    assert seen == {"DAMP", "STAND", "POLICY"}, seen
    print("fuzz ok: 20000 ticks through", ", ".join(sorted(seen)), "with finite commands inside the limits")


def fake_unitree(msg) -> dict:
    """Stand-ins for the unitree_sdk2py modules Bridge imports; the lowstate subscriber delivers ``msg`` the moment it
    is initialised, as DDS may."""

    class Switcher:
        def SetTimeout(self, t):
            pass

        def Init(self):
            pass

        def CheckMode(self):
            return 0, {"name": ""}

    class Channel:
        def __init__(self, *a):
            pass

        def Init(self, handler=None, depth=0):
            if handler is not None:
                handler(msg)

        def Write(self, cmd):
            pass

    class Crc:
        def Crc(self, cmd):
            return 0

    names = [
        "unitree_sdk2py",
        "unitree_sdk2py.comm",
        "unitree_sdk2py.comm.motion_switcher",
        "unitree_sdk2py.comm.motion_switcher.motion_switcher_client",
        "unitree_sdk2py.core",
        "unitree_sdk2py.core.channel",
        "unitree_sdk2py.idl",
        "unitree_sdk2py.idl.default",
        "unitree_sdk2py.idl.unitree_hg",
        "unitree_sdk2py.idl.unitree_hg.msg",
        "unitree_sdk2py.idl.unitree_hg.msg.dds_",
        "unitree_sdk2py.utils",
        "unitree_sdk2py.utils.crc",
    ]
    mods = {n: types.ModuleType(n) for n in names}
    mods["unitree_sdk2py.comm.motion_switcher.motion_switcher_client"].MotionSwitcherClient = Switcher
    ch = mods["unitree_sdk2py.core.channel"]
    ch.ChannelFactoryInitialize, ch.ChannelPublisher, ch.ChannelSubscriber = (lambda *a: None), Channel, Channel
    low_cmd = lambda: types.SimpleNamespace(motor_cmd=[types.SimpleNamespace() for _ in range(N)])  # noqa: E731
    mods["unitree_sdk2py.idl.default"].unitree_hg_msg_dds__LowCmd_ = low_cmd
    mods["unitree_sdk2py.idl.unitree_hg.msg.dds_"].LowCmd_ = mods[
        "unitree_sdk2py.idl.unitree_hg.msg.dds_"
    ].LowState_ = object
    mods["unitree_sdk2py.utils.crc"].CRC = Crc
    return mods


@contextlib.contextmanager
def fake_bridge(state_port: int = 0):
    """A Bridge on free ports (the policy process's state socket at ``state_port``) with unitree_sdk2py stood in for;
    the modules and ports put back after."""
    mods = fake_unitree(None)
    saved = {n: sys.modules.get(n) for n in mods}
    ports = bridge.TARGET_PORT, bridge.TAP_PORT, bridge.STATE_PORT
    sys.modules.update(mods)
    bridge.TARGET_PORT, bridge.TAP_PORT, bridge.STATE_PORT = 0, 0, state_port
    try:
        b = bridge.Bridge(META, "lo", np.full(N, -1.0), np.full(N, 1.0))
        yield b
        b.out.close()
    finally:
        bridge.TARGET_PORT, bridge.TAP_PORT, bridge.STATE_PORT = ports
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def test_bridge_takes_tap_state():
    """The bridge takes the robot's state from state_tap's packets (mode_machine in the last byte), keeps it for its
    watchdog and forwards it to the policy process with its own mode."""
    pol = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # the policy process's state socket
    pol.bind(("127.0.0.1", 0))
    pol.settimeout(2.0)
    with fake_bridge(pol.getsockname()[1]) as b:
        q = np.full(N, 0.1)
        pkt = struct.pack(
            bridge.STATE_FMT, 12.5, *q, *np.zeros(N), *np.zeros(N), 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 9.81, 3, 0, 0, 0, 0, 5
        )
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(pkt, ("127.0.0.1", b.tap.getsockname()[1]))
        fwd = struct.unpack(bridge.STATE_FMT, pol.recv(4096))
    assert np.allclose(b.state[0], 0.1) and b.state[8] == 5 and b.state[6] == 3 and b.t_state == 12.5, (
        "the tap's state was taken"
    )
    assert fwd[0] == 12.5 and np.allclose(fwd[1 : 1 + N], 0.1) and fwd[-1] == 0, (
        "forwarded with the bridge's mode (DAMP)"
    )
    print("bridge state ok: state_tap's packet taken (mode_machine 5, keys) and forwarded with the bridge's mode")


def test_targets_by_stamp():
    """Targets are aged and ordered by the policy process's stamp: a target computed 10 s ago is 10 s old, and a
    restarted policy process (seq from 1 after 900) is taken at once."""
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(b, seq: int, t: float, v: float, taken: bool):
        before = b.t_target
        out.sendto(struct.pack(bridge.TARGET_FMT, seq, t, *np.full(N, v)), ("127.0.0.1", b.inp.getsockname()[1]))
        t_end = time.monotonic() + (1.0 if taken else 0.05)
        while b.t_target == before and time.monotonic() < t_end:
            time.sleep(0.001)
        assert (b.t_target != before) == taken, (seq, t, v)

    with fake_bridge() as b:
        send(b, 1, time.monotonic() - 10.0, 0.1, True)
        assert time.monotonic() - b.t_target > 10.0, "a target computed 10 s ago is 10 s old"
        send(b, 900, time.monotonic(), 0.2, True)
        send(b, 1, time.monotonic(), 0.3, True)
        assert b.seq == 1 and np.allclose(b.target, 0.3), "a restarted policy process's first target"
        send(b, 2, b.t_target - 0.01, 0.4, False)  # older than the one held
        send(b, 3, time.monotonic() + 1.0, 0.5, False)  # ahead of this machine's clock
        send(b, 4, math.nan, 0.6, False)
        assert np.allclose(b.target, 0.3)
    print("target stamps ok: aged by the policy's stamp, a restart taken at once, older / future / NaN stamps refused")


if __name__ == "__main__":
    test_sequence()
    test_faults()
    test_bad_target_not_taken()
    test_targets_past_limits()
    try:
        test_rollout_targets_not_damped()
    except unittest.SkipTest as e:
        print(f"test_rollout_targets_not_damped skipped: {e}")
    test_start_upright_new_press()
    test_fault_beats_b()
    test_damping_commands_finite()
    test_fuzz()
    test_bridge_takes_tap_state()
    test_targets_by_stamp()
