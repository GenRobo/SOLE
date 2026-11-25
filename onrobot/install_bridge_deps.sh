#!/bin/bash
# What onrobot/bridge.py needs on the G1's Orin (Python 3.8, no PyPI wheel of cyclonedds 0.10.2 for aarch64), built from
# sources copied over from a laptop (onrobot/README.md) into ~/sole_robot/src:
#   src/cyclonedds          github.com/eclipse-cyclonedds/cyclonedds, tag 0.10.2 (the DDS of Unitree's SDK)
#   src/cyclonedds-python   github.com/eclipse-cyclonedds/cyclonedds-python, tag 0.10.2
#   src/unitree_sdk2_python github.com/unitreerobotics/unitree_sdk2_python
# Installs nothing system-wide: the C library into ~/sole_robot/cyclonedds, the Python packages into pylib/.
# Usage (on the robot, ~5 min): bash onrobot/install_bridge_deps.sh
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
mkdir -p logs
LOG=logs/bridge_deps_build.log
export CYCLONEDDS_HOME=$ROOT/cyclonedds
export SOURCE_DATE_EPOCH=1704067200  # the robot's clock reads 1970 and wheels (zip) refuse dates before 1980
echo "building CycloneDDS 0.10.2 (log: $LOG)"
cmake -S src/cyclonedds -B src/cyclonedds/build -DCMAKE_INSTALL_PREFIX="$CYCLONEDDS_HOME" -DBUILD_EXAMPLES=OFF \
  -DBUILD_TESTING=OFF -DENABLE_SSL=OFF -DENABLE_SHM=OFF -DCMAKE_BUILD_TYPE=Release > $LOG 2>&1
cmake --build src/cyclonedds/build --target install -j6 >> $LOG 2>&1
echo "installing the cyclonedds Python binding and unitree_sdk2py into pylib/"
pip3 install --no-build-isolation --no-deps --target pylib ./src/cyclonedds-python >> $LOG 2>&1
# unitree_sdk2py by copying the package (pip --target dropped its crc_aarch64.so and the sub-packages without
# __init__.py: the bridge would release sport mode and then fail on its first command's CRC); its opencv: video only
rm -rf pylib/unitree_sdk2py pylib/unitree_sdk2py-*.dist-info pylib/unitree_sdk2py-*.egg-info
cp -r src/unitree_sdk2_python/unitree_sdk2py pylib/
LD_LIBRARY_PATH=$CYCLONEDDS_HOME/lib PYTHONPATH=$ROOT/pylib python3 -c "
import cyclonedds, unitree_sdk2py
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
CRC().Crc(unitree_hg_msg_dds__LowCmd_())
print('bridge dependencies OK:', cyclonedds.__file__)"
