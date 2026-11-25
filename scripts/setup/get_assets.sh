#!/bin/bash
# Download the robot and sensor data into data/ and build the simulation assets.
#  - Unitree G1 description (BSD-3-Clause, Unitree), via the LAFAN1 retargeting dataset's copy on Hugging Face
#  - Livox MID-360 scan pattern from Omni-Perception (Wang et al., CoRL 2025), pinned to a commit
# then: MJCF with a free pelvis, the training collision model (flat soles of seven capsules, capsules on the legs and
# torso), the foot-and-ankle model for the foot drops, and the depth camera's masks of the robot's own body.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
HF=https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset
API=https://huggingface.co/api/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main
OMNI=https://raw.githubusercontent.com/aCodeDog/OmniPerception/a1059ae3ffb91ebea2854f8633a28027a0477d1c
mkdir -p data/g1_description/meshes data/sensors data/models
[ -f data/g1_description/g1_29dof_rev_1_0.urdf ] || \
  curl -sfL -o data/g1_description/g1_29dof_rev_1_0.urdf "$HF/resolve/main/robot_description/g1/g1_29dof_rev_1_0.urdf"
for f in $(curl -s "$API/robot_description/g1/meshes" | $PY -c "import json, sys; [print(x['path']) for x in json.load(sys.stdin)]"); do
  [ -f "data/g1_description/meshes/$(basename "$f")" ] || curl -sfL -o "data/g1_description/meshes/$(basename "$f")" "$HF/resolve/main/$f"
done
[ -f data/sensors/mid360.npy ] || curl -sfL -o data/sensors/mid360.npy \
  "$OMNI/LidarSensor/LidarSensor/sensor_pattern/sensor_lidar/scan_mode/mid360.npy"
echo "9fa0165576f0060488254f04bd647a891004d4f4faa6e9b03b69d830c117c9a3  data/sensors/mid360.npy" | sha256sum -c -
$PY scripts/setup/urdf_to_mjcf.py
$PY scripts/setup/mjcf_to_usd.py
$PY scripts/setup/make_collision_variant.py
$PY scripts/setup/make_leg_usd.py
$PY scripts/setup/body_masks.py
echo "assets ready in data/"
