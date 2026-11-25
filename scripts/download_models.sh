#!/bin/bash
# Download the released models into data/models/:
#   label_model.pt            the affordance label model, fitted to 8 M foot drops
#   encoder_sole.pt           the SOLE encoder (heights, sigma and affordance from LiDAR and depth)
#   encoder_heights_only.pt   the encoder of the heights-only baseline
#   policy_sole.pt            the paper's policy (26k iterations)
#   policy_sole_g1.pt         the natural-gait fine-tune that runs on the G1
#   policy_heights_only.pt    the heights-only baseline policy
#   bundle_sole_g1/           the robot bundle of policy_sole_g1 (policy.onnx, perception.onnx, meta.json)
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${1:-v1.0}
URL=https://github.com/GenRobo/SOLE/releases/download/$TAG/sole_models_$TAG.tar.gz
mkdir -p data
curl -fL "$URL" | tar -xz -C data
(cd data && sha256sum --quiet -c models/SHA256SUMS) && echo "models ready in data/models/"
