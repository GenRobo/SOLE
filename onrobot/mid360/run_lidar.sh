#!/bin/bash
# The G1's MID-360 as onrobot/robot_loop.py and perception_check.py read it: livox_ros_driver2 (1.2.4, the Livox SDK2 of
# the robot's image) publishing /livox/lidar as PointCloud2 with per-point times (xfer_format 0), one 0.1 s sweep per
# message, in the sensor's raw frame (MID360_config.json extrinsic all 0: meta.json's mount turns it upside down), on
# this machine only (../ros_env.sh: CycloneDDS on loopback, the clouds stay off the robot's DDS network).
# The LiDAR at 192.168.123.120 sends to this machine (192.168.123.164) once the driver has configured it.
# LIVOX_WS: the colcon workspace with livox_ros_driver2 built (default: ../../livox_ws beside onrobot/).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
LIVOX_WS=${LIVOX_WS:-$HERE/../../livox_ws}
set +u
source "$HERE/../ros_env.sh"
# the driver only sends the sweeps: the plain loopback config, never ros_env.sh's large receive buffer
# (cyclonedds_rx.xml; the driver would not start if the kernel did not allow it)
export CYCLONEDDS_URI="file://$HERE/../cyclonedds_lo.xml"
source "$LIVOX_WS/install/setup.bash"
# no virtual-memory cap: under a 3 GB `ulimit -v` CycloneDDS cannot create its domain
while true; do  # a driver that dies (e.g. std::bad_alloc while TensorRT builds its engines) is started again
  ros2 run livox_ros_driver2 livox_ros_driver2_node --ros-args \
    -p xfer_format:=0 -p multi_topic:=0 -p data_src:=0 -p publish_freq:=10.0 -p output_data_type:=0 \
    -p frame_id:=livox_frame -p user_config_path:="$HERE/MID360_config.json" -p cmdline_input_bd_code:=livox0000000001 || true
  echo "[run_lidar] livox_ros_driver2 exited; starting it again in 1 s"
  sleep 1
done
