#!/bin/bash
set -euo pipefail
export USE_HUB_KERNELS=0
export PATH=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin:$PATH
PY=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin/python
REPO=/lhome/ific/d/dancon/grant-extraction
"$PY" "$REPO/scripts/sft/train_lora.py" \
    --train "$REPO/data/sft/train_augmented.jsonl" \
    --out "$REPO/runs/variant_c_augmented/lora-adapter"