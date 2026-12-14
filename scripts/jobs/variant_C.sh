#!/bin/bash
set -euo pipefail
export USE_HUB_KERNELS=0
PY=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin/python
REPO=/lhome/ific/d/dancon/grant-extraction
ADAPTER="$REPO/runs/variant_c_augmented/lora-adapter"
OUT="$REPO/runs/variant_c_augmented/eval"
mkdir -p "$OUT"
"$PY" "$REPO/scripts/sft/variant_C.py" \
    "$REPO/data/gold/942439.json" \
    --adapter "$ADAPTER" \
    --out "$OUT"