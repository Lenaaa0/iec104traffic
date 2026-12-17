#!/usr/bin/env bash
# Train the new condition-to-edit ChatGLM2 field model.
# Initialisation from scene.pt only copies into the new checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=.
export PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

python -m iec104_native.tamper.train_field \
  --init iec104_native/output/sandi_fields/scene.pt \
  --out iec104_native/output/tamper_v1/trajectory_model/tamper_field_v1.pt \
  --steps 2000 --batch 4 --lr 0.0002 \
  --validate-every 250 --seed 20261217
