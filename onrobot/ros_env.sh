# ROS 2 foxy for the processes that use ROS (MID-360 driver, perception_check.py, robot_loop.py); sourced by
# mid360/run_lidar.sh, run_perception_check.sh and run_policy.sh. Not for state_tap or the bridge: they run
# unitree_sdk2 on CycloneDDS 0.10 on eth0 and must not see CYCLONEDDS_URI.
# On foxy's default Fast DDS 2.1.4 every /livox/lidar subscriber can print std::bad_alloc and grow to ~12 GB within ~20 s
# (then the OOM killer takes it). On CycloneDDS (the apt rmw_cyclonedds_cpp, Cyclone 0.7) the driver and the subscribers
# hold 10 Hz at ~30 MB. The clouds stay on this machine: loopback only, unicast discovery (lo has no multicast), see
# cyclonedds_lo.xml.
# The driver picks Unitree's ~/cyclonedds_ws rmw (Cyclone 0.10.2: livox_ws was built with it in its prefix chain), the
# Python processes foxy's (0.7); they interoperate over loopback.
source /opt/ros/foxy/setup.bash
export ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ROS_ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CYCLONEDDS_URI="file://$ROS_ENV_DIR/cyclonedds_lo.xml"
# The readers of the 0.5 MB LiDAR sweeps get a 4 MB socket receive buffer (cyclonedds_rx.xml; on the 208 kB default
# ~1-5 % of sweeps lose fragments and come a 100 ms DDS repair cycle late).
# Only when the kernel allows it (setup_robot.sh raises net.core.rmem_max each boot): Cyclone refuses to start when it
# cannot get the configured minimum. mid360/run_lidar.sh keeps the driver on cyclonedds_lo.xml alone (it only sends)
if [ "$(cat /proc/sys/net/core/rmem_max 2>/dev/null || echo 0)" -ge 8388608 ]; then
  export CYCLONEDDS_URI="$CYCLONEDDS_URI,file://$ROS_ENV_DIR/cyclonedds_rx.xml"
else
  echo "[ros_env] net.core.rmem_max is $(cat /proc/sys/net/core/rmem_max 2>/dev/null) (< 8 MB: sudo onrobot/setup_robot.sh not run since boot?): LiDAR sweeps on the 208 kB default buffer, ~1-5 % arrive 100 ms late" >&2
fi
