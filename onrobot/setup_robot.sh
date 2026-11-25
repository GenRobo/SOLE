#!/bin/bash
# Per-boot root setup of the G1's Orin NX for the SOLE runtime (onrobot/README.md). Run after every power-on:
#   sudo onrobot/setup_robot.sh
# None of it persists across a reboot. What it does:
#   1. jetson_clocks: CPU, GPU and memory clocks pinned at their maximum (nvpmodel stays MAXN)
#   2. the head D435i without USB power saving: autosuspend off, no USB 3 link power management (U1/U2) for 8086:0b3a,
#      its hub and itself kept awake (the camera can drop off USB with protocol errors and LPM failures)
#   3. uvcvideo bound to the D435i when it has no /dev/video*: the pyrealsense2 wheel reads it through V4L2, and on some
#      boots the driver is loaded but not bound to the camera
#   4. where the camera is: it must sit on the Orin's own USB 3 port (2-3), not behind the internal Realtek hub
#      (0bda:0411, 2-2), whose USB 3 lane failed with the camera (protocol errors, resets, "Cannot enable")
#   5. net.core.rmem_max 8 MB: the ceiling for the LiDAR readers' 4 MB DDS receive buffer (ros_env.sh,
#      cyclonedds_rx.xml); sockets that ask for nothing keep the 208 kB default
set -u
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }

jetson_clocks && echo "jetson_clocks: on (GPU $(cat /sys/devices/platform/17000000.ga10b/devfreq/17000000.ga10b/cur_freq 2>/dev/null) Hz)"

# a LiDAR sweep (~0.5 MB, one burst on loopback) overflows the 208 kB socket buffer of the process reading it in ~1-5 % of
# sweeps, and CycloneDDS repairs the lost fragments a cycle later (+100 ms)
sysctl -q -w net.core.rmem_max=8388608 && echo "net.core.rmem_max: $(cat /proc/sys/net/core/rmem_max) (LiDAR readers' DDS receive buffer: ros_env.sh)"

echo -1 > /sys/module/usbcore/parameters/autosuspend
q=$(cat /sys/module/usbcore/parameters/quirks)
case ",$q," in
  *,8086:0b3a:k,*) ;;
  *) echo "${q:+$q,}8086:0b3a:k" > /sys/module/usbcore/parameters/quirks ;;
esac
echo "usb: autosuspend $(cat /sys/module/usbcore/parameters/autosuspend), quirks [$(cat /sys/module/usbcore/parameters/quirks)]"

cam=""
for d in /sys/bus/usb/devices/*; do
  [ "$(cat "$d/idVendor" 2>/dev/null):$(cat "$d/idProduct" 2>/dev/null)" = "8086:0b3a" ] && cam=$d
done
if [ -z "$cam" ]; then
  echo "D435i: not on the USB bus (power-cycle the robot; if it stays away, check the head camera's cable)"
  exit 1
fi
hub=$(dirname "$(readlink -f "$cam")")
for d in "$cam" "$hub"; do  # the camera and what it hangs on
  [ -w "$d/power/control" ] && echo on > "$d/power/control"
done
if ! ls /dev/video* > /dev/null 2>&1; then  # nothing bound: probe the camera again (nothing else here uses uvcvideo)
  modprobe -r uvcvideo && modprobe uvcvideo
  sleep 3
fi
ls /dev/video* > /dev/null 2>&1 || { echo "D435i: no /dev/video* after reloading uvcvideo (journalctl -k | grep -i uvc)"; exit 1; }
speed=$(cat "$cam/speed")
parent="$(cat "$hub/idVendor" 2>/dev/null):$(cat "$hub/idProduct" 2>/dev/null)"
echo "D435i: $(basename "$cam") at $speed Mb/s on $parent, $(ls /dev/video* | tr '\n' ' ')"
[ "$parent" = "0bda:0411" ] && echo "  WARNING: behind the internal Realtek hub, whose USB 3 lane failed with this camera: use the Orin's own USB 3 port (2-3)"
[ "$speed" -lt 5000 ] && echo "  WARNING: USB 2 ($speed Mb/s): enough for the encoder's depth, not for the colour stream beside it"
exit 0
