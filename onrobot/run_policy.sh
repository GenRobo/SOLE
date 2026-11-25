#!/bin/bash
# The policy on the G1 (onrobot/README.md "First policy test"): the MID-360 driver and the bridge (owns the motors and
# their watchdog; releases Unitree's sport mode when it starts: the robot goes limp, so it must hang on the gantry or be
# held) in the background, robot_loop.py in the foreground. Ctrl-C stops robot_loop first (no more targets: the bridge
# damps), then the bridge (damping on its way out), then the LiDAR. Logs in $LOGS.
# Usage (on the robot, the encoder check stopped; DRY=1 in front: nothing reaches the motors, for checks):
#   onrobot/run_policy.sh deploy/sole_g1 [robot_loop.py options, e.g. --harness 0.7,0.8 --vx_max 0.3]
# Remote: START = stand up (3 s to the default pose), A = policy, B = back to standing, L1 + L2 = damping (e-stop),
# left stick forward = walk, right stick sideways = turn.
# --record (a robot_loop.py option): onrobot/recorder.py beside the loop, at the lowest CPU priority on one core: the
# sensors, maps and steps in $LOGS/rec_<time>, the map live on port 47300.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUNDLE=${1:?bundle directory}
shift
IFACE=${IFACE:-eth0}
LOGS=${LOGS:-$ROOT/logs}
mkdir -p "$LOGS"
cd "$ROOT"
if pgrep -x state_tap > /dev/null || pgrep -f "onrobot/perception_check[.]py" > /dev/null; then
  echo "the robot-state port is taken: stop the encoder check (or what an earlier run left running) first:"
  pgrep -a -x state_tap; pgrep -af "onrobot/perception_check[.]py"
  echo "  pkill -INT -f onrobot/perception_check.py; pkill -x state_tap; pkill -f onrobot/mid360/run_lidar.sh; pkill -f livox_ros_driver2_node"
  exit 1
fi
# a recorder an earlier run left running holds the record and viewer ports: the new one could not start, and this run's
# sweeps would go into the old run's directory
if pgrep -f "onrobot/recorder[.]py" > /dev/null; then
  echo "a recorder from an earlier run is still running (it holds the record and viewer ports):"
  pgrep -af "onrobot/recorder[.]py"
  echo "  pkill -f onrobot/recorder.py"
  exit 1
fi
# Ctrl-C or a kill (INT / TERM, e.g. pkill -TERM -f 'onrobot/run_policy[.]sh' from another shell): the loop stops (no
# targets: the bridge damps within 60 ms), then the bridge sends 0.5 s of damping and exits, then the state tap and the
# LiDAR stop. A closed terminal does not stop it (a dropped SSH link must not put the robot down mid-run): hang-ups are
# ignored here and in everything started below, and the log copies to the terminal outlive it (tee
# --output-error=warn); the remote keeps working (B: stand, L1 + L2: damping)
cleanup() {
  trap - EXIT
  trap '' INT TERM HUP  # a second Ctrl-C must not end the cleanup half-way (the state tap and the LiDAR left running
  # would hold the robot-state port)
  set +e  # a process already gone (kill fails) must not end the cleanup, or run_lidar.sh's restart loop keeps the
  # driver up after the script
  [ -n "${LOOP:-}" ] && kill "$LOOP" 2>/dev/null && wait "$LOOP" 2>/dev/null
  sleep 0.2  # the bridge sees the targets stop and damps
  [ -n "${BRIDGE:-}" ] && kill -TERM "$BRIDGE" 2>/dev/null && wait "$BRIDGE" 2>/dev/null
  [ -n "${TAP:-}" ] && kill "$TAP" 2>/dev/null
  [ -n "${REC:-}" ] && kill "$REC" 2>/dev/null
  [ -n "${LIDAR:-}" ] && kill "$LIDAR" 2>/dev/null
  pkill -f -- "lib/livox_ros_driver2/livox_ros_driver2_node" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
trap '' HUP  # before anything starts: the children inherit it
pid_of() {  # the newest process matching $1, waiting up to 10 s for it to start
  for _ in $(seq 50); do p=$(pgrep -n -f "$1") && { echo "$p"; return; }; sleep 0.2; done
}
onrobot/mid360/run_lidar.sh > "$LOGS/lidar.log" 2>&1 &
LIDAR=$!
# the robot's state for the bridge: the C++ tap (the bridge's own Python DDS reader lagged ~110 ms)
[ -x onrobot/state_tap/build/state_tap ] || { cmake -S onrobot/state_tap -B onrobot/state_tap/build -DCMAKE_BUILD_TYPE=Release && cmake --build onrobot/state_tap/build -j"$(nproc)"; }
onrobot/state_tap/build/state_tap "$IFACE" -m 127.0.0.1:47212 > "$LOGS/state_tap.log" 2>&1 &
TAP=$!
# the bridge without ROS in its environment (ROS foxy ships another CycloneDDS): unitree_sdk2py on CycloneDDS 0.10.2;
# DRY=1: commands to rt/lowcmd_dry, Unitree's mode left alone (no motor moves)
env -u PYTHONPATH LD_LIBRARY_PATH="$ROOT/cyclonedds/lib" PYTHONPATH="$ROOT/pylib:$ROOT" \
  python3 onrobot/bridge.py "$BUNDLE" --iface "$IFACE" ${DRY:+--dry} 2>&1 | tee --output-error=warn "$LOGS/bridge.log" &
BRIDGE=$(pid_of "onrobot/bridge[.]py")
set +u
source onrobot/ros_env.sh  # CycloneDDS on loopback (not foxy's Fast DDS: /livox/lidar ran out of memory)
export PYTHONPATH="$ROOT/pylib:$ROOT:$PYTHONPATH"
case " $* " in *" --record "*)
  python3 onrobot/recorder.py --out "$LOGS/rec_$(date +%Y%m%d_%H%M%S)" > "$LOGS/recorder.log" 2>&1 &
  REC=$! ;;
esac
python3 onrobot/robot_loop.py "$BUNDLE" --backend tensorrt "$@" 2>&1 | tee --output-error=warn "$LOGS/robot_loop.log" &
LOOP=$(pid_of "onrobot/robot_loop[.]py")
wait
