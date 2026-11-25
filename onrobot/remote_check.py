"""The wireless remote as the bridge reads it (bridge.parse_remote on rt/lowstate), read-only: prints every change of
the pressed buttons, the sticks when they move, and what the bridge would do with the combination (START, A, B, L1 +
L2), after Unitree's current mode ('' once L2 + R2 put the robot in development mode). Run before a policy test to see
that the e-stop reaches the bridge. Nothing is published.

Usage (on the robot): LD_LIBRARY_PATH=cyclonedds/lib PYTHONPATH=pylib:. python3 onrobot/remote_check.py [--seconds 60]
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from onrobot.bridge import L1, L2, START, A, B, parse_remote, pressed

NAMES = ["R1", "L1", "START", "SELECT", "R2", "L2", "F1", "F2", "A", "B", "X", "Y", "UP", "RIGHT", "DOWN", "LEFT"]


def meaning(keys: int) -> str:
    if pressed(keys, L1, L2):
        return "E-STOP (damping from any state)"
    if pressed(keys, START):
        return "stand up (from damping)"
    if pressed(keys, A):
        return "policy (from standing, with sane targets)"
    if pressed(keys, B):
        return "back to standing (from the policy)"
    return ""


def main():
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--iface", default="eth0")
    a = ap.parse_args()
    ChannelFactoryInitialize(0, a.iface)
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

    msc = MotionSwitcherClient()
    msc.SetTimeout(5.0)
    msc.Init()
    _, res = msc.CheckMode()  # a query: changes nothing
    name = (res or {}).get("name", "?")
    print(
        f"Unitree mode: {name!r} "
        + (
            "(development mode: Unitree's controller released)"
            if name == ""
            else "(Unitree's controller active: L2 + R2 for development mode)"
        ),
        flush=True,
    )
    lock, last = threading.Lock(), [None]

    def cb(msg):
        with lock:
            last[0] = parse_remote(msg.wireless_remote)

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(cb, 10)
    print(f"press buttons on the remote for {a.seconds:.0f} s (L1 + L2 must read E-STOP)", flush=True)
    prev_keys, prev_sticks, t0, seen = None, None, time.monotonic(), set()
    while time.monotonic() - t0 < a.seconds:
        with lock:
            got = last[0]
        if got is not None:
            keys, sticks = got
            if keys != prev_keys:
                names = [n for i, n in enumerate(NAMES) if keys >> i & 1]
                print(
                    f"{time.monotonic() - t0:6.1f} s  buttons: {' + '.join(names) or '-':16s} {meaning(keys)}",
                    flush=True,
                )
                seen.add(meaning(keys))
                prev_keys = keys
            if prev_sticks is None or max(abs(x - y) for x, y in zip(sticks, prev_sticks)) > 0.2:
                print(
                    f"{time.monotonic() - t0:6.1f} s  sticks lx {sticks[0]:+.2f} ly {sticks[1]:+.2f} rx "
                    f"{sticks[2]:+.2f} ry {sticks[3]:+.2f}",
                    flush=True,
                )
                prev_sticks = sticks
        time.sleep(0.01)
    print(
        "E-STOP seen" if "E-STOP (damping from any state)" in seen else "E-STOP NOT seen: do not run the policy",
        flush=True,
    )


if __name__ == "__main__":
    main()
