# SOLE on the Unitree G1

The robot side of a SOLE deployment bundle, torch-free. It runs the policy and the SOLE encoder on a Unitree G1 (29
DoF) with the head sensors the policy was trained for: a Livox MID-360 mounted upside down and a RealSense D435i, both
read by the G1's Orin NX. A bundle is a directory with `policy.onnx`, `perception.onnx` and `meta.json` (see
`scripts/export_bundle.py`); the examples below use `deploy/sole_g1`.

| where | what |
|---|---|
| laptop, 192.168.123.99 | exports the bundle, copies files over, watches the logs |
| Orin NX, 192.168.123.164 (user `unitree`) | `state_tap/` (read-only `rt/lowstate`), `mid360/run_lidar.sh` (livox_ros_driver2), the encoder check, the bridge and the policy loop |
| motion PC, 192.168.123.161 | Unitree's controller |
| MID-360, 192.168.123.120 | sends to the Orin once the driver has configured it |

The processes on the Orin:

- `state_tap` (C++): subscribes to `rt/lowstate` and forwards the robot's state over UDP. It never commands the motors.
- `mid360/run_lidar.sh`: livox_ros_driver2 publishing `/livox/lidar` (one 0.1 s sweep per message, per-point times, the
  sensor's raw frame).
- `perception_check.py`: the encoder on the real sensors, without the policy (the encoder check).
- `bridge.py`: owns the motors. Its watchdog drops the robot into damping when the policy's targets stop, go stale or are
  not finite, when the torso tilts past 60 degrees or the robot's state is stale.
- `robot_loop.py`: odometry-free state history, sweep de-skew, body self-filter, the encoder and the 50 Hz policy;
  targets go to the bridge.
- `recorder.py` (optional): writes each sweep and control step to disk at the lowest CPU priority.

## Laptop: export and check the bundle

From the repository root (training environment):

```sh
.venv/bin/python scripts/export_bundle.py data/models/policy_sole_g1.pt --out deploy/sole_g1 \
    --perception data/models/encoder_sole.pt [--dump DUMP.npz]
```

With an evaluation dump (`scripts/evaluate.py ... --dump_deploy DUMP.npz`, see `scripts/export_bundle.py`) the bundle
also holds `parity_cases.npz`, and `onrobot/check_bundle.py` compares the bundle as the robot runs it against the torch
modules it was exported from:

```sh
python onrobot/check_bundle.py deploy/sole_g1 --backend onnxruntime   # ends with BUNDLE OK
```

`scripts/sim2sim.py deploy/sole_g1` runs the same robot-side code in MuJoCo with simulated sensors before the robot does.

## Laptop: network

Plug the laptop into the robot's Ethernet port. A static profile that leaves the laptop's Wi-Fi as the default route:

```sh
nmcli con add type ethernet con-name unitree ifname <wired-iface> ipv4.method manual \
  ipv4.addresses 192.168.123.99/24 ipv4.never-default yes ipv6.method disabled connection.autoconnect-priority 10
ssh-copy-id unitree@192.168.123.164   # once; the link comes up 1-2 min after the robot powers on
```

Without a static address (no admin rights on the laptop), the Orin answers on its IPv6 link-local address: find it with
`ping ff02::1%<iface>` and the neighbour table (`ip -6 neigh`), then `ssh unitree@fe80::...%<iface>`.

## One-time install on the robot

The Orin (Ubuntu 20.04, JetPack 5.1.1 / L4T R35.3.1, Python 3.8, TensorRT 8.5, ROS 2 foxy, Livox SDK2 and unitree_sdk2
in `/usr/local`) has no internet: fetch on the laptop and copy over the LAN. Everything lives in `~/sole_robot` and
nothing is installed system-wide.

On the laptop, from the repository root:

```sh
mkdir -p /tmp/robot_wheels && pip download pyrealsense2==2.55.1.6486 onnxruntime==1.19.2 mujoco==3.2.3 \
  --platform manylinux2014_aarch64 --platform manylinux_2_17_aarch64 --platform manylinux_2_27_aarch64 \
  --platform manylinux_2_28_aarch64 --python-version 3.8 --only-binary=:all: -d /tmp/robot_wheels
git clone --depth 1 --branch 1.2.4 https://github.com/Livox-SDK/livox_ros_driver2.git /tmp/livox_ros_driver2  # matches the Livox SDK2 on the robot
R=unitree@192.168.123.164:sole_robot
ssh unitree@192.168.123.164 'mkdir -p ~/sole_robot/livox_ws/src ~/sole_robot/deploy ~/sole_robot/data'
rsync -a /tmp/robot_wheels $R/
rsync -a --exclude .git /tmp/livox_ros_driver2/ $R/livox_ws/src/livox_ros_driver2/
rsync -a --exclude __pycache__ --exclude build onrobot $R/
rsync -a deploy/sole_g1 $R/deploy/
rsync -a data/g1_description $R/data/
```

On the robot:

```sh
cd ~/sole_robot
pip3 install --no-index --no-deps --target pylib $(ls robot_wheels/*.whl | grep -v numpy)  # numpy: the system's 1.24
source /opt/ros/foxy/setup.bash
(cd livox_ws/src/livox_ros_driver2 && ./build.sh ROS2)
cmake -S onrobot/state_tap -B onrobot/state_tap/build && cmake --build onrobot/state_tap/build -j8
PYTHONPATH=pylib python3 onrobot/check_bundle.py deploy/sole_g1 --backend tensorrt   # builds the TensorRT engines (~3 min): BUNDLE OK
```

The bridge needs `unitree_sdk2py` on CycloneDDS 0.10.2, which PyPI has no aarch64 wheel of. On the laptop:

```sh
git clone --depth 1 --branch 0.10.2 https://github.com/eclipse-cyclonedds/cyclonedds.git /tmp/src/cyclonedds
git clone --depth 1 --branch 0.10.2 https://github.com/eclipse-cyclonedds/cyclonedds-python.git /tmp/src/cyclonedds-python
git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python.git /tmp/src/unitree_sdk2_python
rsync -a --exclude .git /tmp/src $R/
```

and on the robot `bash onrobot/install_bridge_deps.sh` (about 5 min; it ends with `bridge dependencies OK`).

To update the code or the bundle later, rsync `onrobot/` or `deploy/sole_g1` again (the `build` exclude keeps the
robot's `state_tap` build). TensorRT engines are cached beside the ONNX files and rebuilt when an ONNX file changes.

## After every power-on

```sh
ssh unitree@192.168.123.164
cd ~/sole_robot && sudo onrobot/setup_robot.sh
```

`setup_robot.sh` pins the CPU, GPU and memory clocks (`jetson_clocks`; the timings below assume it), switches off USB
power saving for the head D435i, binds `uvcvideo` to it so `/dev/video*` exists (the pyrealsense2 wheel reads the camera
through V4L2), and raises `net.core.rmem_max` for the LiDAR readers' DDS receive buffer. None of this persists across
reboots.

The D435i must be on the Orin's own USB 3 port (`2-3`; `setup_robot.sh` prints where it is and warns otherwise). Behind
the internal Realtek hub (`2-2`) its USB 3 link fails within seconds. Leave Unitree's head-video service
(`videohub_pc4`) running: the depth stream holds beside it, and stopping it makes Unitree's master service restart it
and drop the SSH sessions.

## Encoder check

The encoder on the robot's own sensors while Unitree's controller (or a gantry) holds the robot. Nothing in it commands
the motors: `state_tap` only subscribes, and no bridge runs. Ctrl-C stops all three processes; logs go to
`~/sole_robot/logs/`.

```sh
cd ~/sole_robot && onrobot/run_perception_check.sh deploy/sole_g1 --backend tensorrt
```

It prints a status line every 2 s. Standing on a level floor:

```
state 0.000 s | lidar last 0.07 s ago | depth 0.01 s ago, reopened 0x | maps 840 skipped 0 | encode 10 ms (p95 11) |
sweep end -> map 38 ms (p95 40) | ground ok: floor 0.74 m below the pelvis (nominal 0.75), tilted 1 deg | viewers 1
```

- `ground ok`: the LiDAR's frame convention is right (the driver publishes the raw upside-down cloud and `meta.json`'s
  mount turns it). `NOT ok ... turned twice` means a driver config with a non-zero extrinsic in
  `mid360/MID360_config.json`.
- `sweep end -> map`: the map's age when published; the policy trained with 20-160 ms.
- `skipped`: sweeps with no depth frame within 0.1 s of their end (the camera is down) or no robot state. With the
  camera on, the encoder never runs without depth.

Each sweep is also streamed over TCP on port 47300 (the message format is in `perception_check.py`) for a viewer on the
laptop.

Options (`run_perception_check.sh BUNDLE ...` passes them on):

- `--harness 0.7,0.8`: on a gantry, drop returns higher than 0.8 m above the stance ground within 0.7 m of the pelvis.
  The straps beside the head are at the LiDAR's height; without this the encoder sees 0.4-0.7 m obstacles around the
  feet. Also a `robot_loop.py` option.
- `--policy`: the shadow policy, the controller on every control step with its targets reported, never sent.
  `--handover` feeds it the default pose at rest (what it gets from the bridge after STAND) instead of the measured
  joints, which on a gantry are far from anything it trained on. The status line shows its largest action and the
  nearest joint limit of its targets. `--vx` gives it a forward command.
- `--no_depth`: LiDAR only, a plumbing check. The upside-down MID-360 on the head cannot see the floor within about 1 m;
  the encoder trained with the D435i covering that zone.

## Running the policy

Safety first:

- **STAND (pure PD on the default pose) does not hold the robot's weight.** The bundle's gains are soft (knee and hip
  roll kp 99, hip pitch and yaw 40, ankle 28.5, arms 14); the policy holds the robot, STAND does not. Run the first tests
  with the robot on a gantry, one person on the remote and one at the gantry, open space ahead.
- Before a test: all 29 motors report (no error codes, 47-48 V).
- The policy's first targets differ from the default pose by up to about 0.4 rad on flat ground (its standing posture):
  expect a visible twitch when it takes over.
- `bridge.py` releases Unitree's sport mode when it starts and takes the motors: the robot goes limp. Never start it
  unless the robot hangs on the gantry or is held.

Remote: START = stand up (the default pose in 3 s), A = policy, B = back to standing, L1 + L2 = damping (e-stop from any
state). In POLICY the left stick forward walks (up to `--vx_max`) and the right stick sideways turns (yaw rate up to
`--turn_rate`); let a stick go and that motion stops.

Steps (robot hanging on the gantry):

0. After power-on: `sudo onrobot/setup_robot.sh`. Optional encoder check with the shadow policy:
   `onrobot/run_perception_check.sh deploy/sole_g1 --backend tensorrt --policy --handover --harness 0.7,0.8`, then
   Ctrl-C (it holds the state port the bridge needs).
1. Remote: L2 + R2, development mode (Unitree's controller lets go, the joints damp).
2. `LD_LIBRARY_PATH=cyclonedds/lib PYTHONPATH=pylib:. python3 onrobot/remote_check.py --seconds 30` shows
   `Unitree mode: ''` (development mode); press L1 + L2, START, A, B: it must end with `E-STOP seen`.
3. Feet just above or touching the floor, the straps carrying the robot, the arms clear of the straps (STAND moves them
   up to 1.8 rad). `onrobot/run_policy.sh deploy/sole_g1 --harness 0.7,0.8 --vx_max 0.3`: wait for
   `[bridge] None -> DAMP start` and `[robot_loop ...] ok` (the first sweep and the floor check; `stop: LiDAR frame
   check: floor ...` means the pelvis hangs too high or too low: it should be 0.75-0.8 m above the floor).
4. START: STAND, the default pose in 3 s with the gantry holding the weight. Try L1 + L2 once (DAMP), START again.
5. Lower the gantry until both feet are flat with part of the weight on them (the knees and ankles sag: soft gains).
6. A: POLICY (`STAND -> POLICY`), sticks at zero. A acts on a new press after the stand-up: holding it does nothing, and
   if it does not hand over (targets not fit yet) release it and press again. Slacken the straps step by step while it
   stands.
7. Stop: sticks to zero, B (STAND: the default pose in 3 s under PD), raise the gantry until it carries the robot,
   L1 + L2 (DAMP), Ctrl-C (the loop stops, then the bridge with 0.5 s of damping). Reboot the robot for Unitree's
   controller, then `sudo onrobot/setup_robot.sh`.

Emergency: L1 + L2 at any time (the robot drops into the straps). Ctrl-C, or a kill of `run_policy.sh`, also stops it:
the loop stops, the bridge damps within 60 ms, sends 0.5 s of damping and exits. A closed terminal or a dropped SSH
link does not stop the run (the remote keeps working).

`DRY=1 onrobot/run_policy.sh ...` runs the whole chain with the bridge's commands on `rt/lowcmd_dry` (no motor reads
it) and Unitree's mode left alone: the remote's state changes print as in a real run, nothing moves. `--record` adds
the recorder (sweeps, maps and control steps in `logs/rec_<time>/`; `python3 onrobot/recorder.py --summary DIR`).

The bridge damps on its own when: the targets are older than 60 ms by the loop's own stamp (the loop stops them when
the map is older than 0.5 s, a sensor is silent for 0.3 s or the perception thread dies), the torso tilts past 60
degrees, a target or the state is not finite or the IMU quaternion is not a unit one, or `rt/lowstate` is older than 60
ms. A is refused until the targets are fresh, finite and inside the joint limits. START leaves DAMP only on a new press
with the torso within 60 degrees of upright. In POLICY the targets go to the motors as in training and in the sim2sim,
past the joint limits too, held within effort / kp past them, where the PD torque saturates anyway.

## Troubleshooting

- `bad_alloc caught` in the logs and memory growing: the ROS processes ran on foxy's default Fast DDS, whose
  `/livox/lidar` subscribers can grow to ~12 GB. Run them through `ros_env.sh` (CycloneDDS on loopback,
  `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`), as the launch scripts do. The robot's `.bashrc` selects CycloneDDS only in
  interactive shells, so commands over `ssh` need it explicitly. `state_tap` and the bridge use unitree_sdk2's CycloneDDS
  0.10 on `eth0` and must not see `ros_env.sh`.
- No `/dev/video*`, or pyrealsense2 says "No device connected": run `sudo onrobot/setup_robot.sh`. If the kernel log
  (`journalctl -k | grep -E "usb 2-|uvc"`) shows `error -71`, "device not accepting address" or a reset loop, the
  camera's USB link is failing: power the robot fully off and on, then check the head camera's cable. A firmware reset:
  `PYTHONPATH=pylib python3 -c "import pyrealsense2 as rs; rs.context().query_devices()[0].hardware_reset()"`.
  `onrobot/depth_check.py` streams the camera alone for 30 s and prints HOLDS or FAILS.
- TensorRT engines rebuild on every start: they are cached beside the ONNX files with `*.engine.json`, keyed on the ONNX
  file's size and modification time (the robot's clock reads 1970, so file times cannot be compared).
- LiDAR sweeps 100 ms late now and then (`--sweep_timing PATH` in `robot_loop.py` or `perception_check.py` logs each
  sweep's stages): `net.core.rmem_max` below 8 MB, `setup_robot.sh` not run since boot (`ros_env.sh` warns).
- A sweep whose points span more than 0.3 s is skipped (stray time stamps); a dead driver is started again by
  `run_lidar.sh`.
- Building Python wheels on the robot: its clock reads 1970 and zip refuses dates before 1980;
  `install_bridge_deps.sh` sets `SOURCE_DATE_EPOCH`.
- No tmux or screen on the robot: `setsid nohup onrobot/run_perception_check.sh ... > logs/check.log 2>&1 &`.
