"""Stream the D435i depth as perception_check.py does and report whether it holds: frames per second, stalls, valid
pixels. A head camera on a failing USB link streams for a few seconds and then drops off (reset loop); this tells a
camera that holds from one that does not before blaming the encoder.

Usage (on the robot): PYTHONPATH=pylib python3 onrobot/depth_check.py [--seconds 30] [--fps 60] [--no_emitter] [--reset]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pyrealsense2 as rs


def wait_device(timeout: float):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            devs = rs.context().query_devices()
            if devs.size():
                return devs[0]
        except RuntimeError:
            pass
        time.sleep(1.0)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--res", default="480x270", help="WxH (perception_check's default)")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--no_emitter", action="store_true", help="IR projector off (less power; a power-supply test)")
    ap.add_argument("--reset", action="store_true", help="firmware reset first (the camera re-enumerates)")
    a = ap.parse_args()
    dev = wait_device(10.0)
    if dev is None:
        print("no D435i (is /dev/video* there? sudo onrobot/setup_robot.sh)")
        return 1
    print(
        f"{dev.get_info(rs.camera_info.name)}, firmware {dev.get_info(rs.camera_info.firmware_version)}, "
        f"USB {dev.get_info(rs.camera_info.usb_type_descriptor)}"
    )
    if a.reset:
        dev.hardware_reset()
        time.sleep(3.0)
        dev = wait_device(30.0)
        if dev is None:
            print("the camera did not come back after the reset")
            return 1
    ds = dev.first_depth_sensor()
    ds.set_option(rs.option.emitter_enabled, 0.0 if a.no_emitter else 1.0)
    w, h = (int(x) for x in a.res.split("x"))
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, a.fps)
    pipe = rs.pipeline()
    pipe.start(cfg)
    t0 = last = time.monotonic()
    n, stalls, f = 0, 0, None
    while time.monotonic() - t0 < a.seconds:
        try:
            f = pipe.wait_for_frames(1000).get_depth_frame()
            n += 1
        except RuntimeError as e:
            stalls += 1
            print(f"{time.monotonic() - t0:5.1f} s: {e}", flush=True)
            if stalls > 3:
                break
        if time.monotonic() - last > 5.0:
            last = time.monotonic()
            print(f"{last - t0:5.1f} s: {n} frames ({n / (last - t0):.1f} fps)", flush=True)
    dt = time.monotonic() - t0
    valid = float((np.asanyarray(f.get_data()) > 0).mean()) if f is not None else 0.0
    try:
        pipe.stop()
    except RuntimeError:
        pass
    ok = stalls == 0 and n > 0.9 * a.fps * a.seconds
    print(
        f"{'HOLDS' if ok else 'FAILS'}: {n} frames in {dt:.1f} s ({n / dt:.1f} fps of {a.fps}), {stalls} stalls, "
        f"{100 * valid:.0f} % valid pixels in the last frame (emitter {'off' if a.no_emitter else 'on'})"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
