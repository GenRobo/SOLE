#!/bin/bash
# The encoder check on the G1 (onrobot/perception_check.py): the read-only state tap and the MID-360 driver in the
# background (logs in $LOGS), the check in the foreground; Ctrl-C stops all three. Nothing here commands the motors.
# Usage (on the robot, from the directory holding onrobot/, deploy/, data/, pylib/, livox_ws/):
#   onrobot/run_perception_check.sh deploy/sole_g1 [perception_check.py options]
# A viewer on the laptop connects to the robot's port 47300 (the stream's format: perception_check.py).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUNDLE=${1:?bundle directory}
shift
IFACE=${IFACE:-eth0}
LOGS=${LOGS:-$ROOT/logs}
mkdir -p "$LOGS"
cd "$ROOT"
[ -x onrobot/state_tap/build/state_tap ] || { cmake -S onrobot/state_tap -B onrobot/state_tap/build -DCMAKE_BUILD_TYPE=Release && cmake --build onrobot/state_tap/build -j"$(nproc)"; }
PIDS=()
cleanup() {
  kill "${PIDS[@]}" 2>/dev/null || true
  pkill -f -- "lib/livox_ros_driver2/livox_ros_driver2_node" 2>/dev/null || true  # ros2 run's child
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM
onrobot/state_tap/build/state_tap "$IFACE" > "$LOGS/state_tap.log" 2>&1 &
PIDS+=($!)
onrobot/mid360/run_lidar.sh > "$LOGS/lidar.log" 2>&1 &
PIDS+=($!)
set +u
source onrobot/ros_env.sh  # CycloneDDS on loopback (not foxy's Fast DDS: /livox/lidar ran out of memory)
export PYTHONPATH="$ROOT/pylib:$ROOT:$PYTHONPATH"
python3 onrobot/perception_check.py "$BUNDLE" "$@"
