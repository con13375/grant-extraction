#!/bin/bash
set -euo pipefail
export USE_HUB_KERNELS=0
PY=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin/python
REPO=/lhome/ific/d/dancon/grant-extraction
"$PY" "$REPO/scripts/sft/train_lora.py"