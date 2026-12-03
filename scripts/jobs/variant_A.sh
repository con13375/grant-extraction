#!/bin/bash
set -euo pipefail

export USE_HUB_KERNELS=0   # ← disables Liger/Triton hub kernels globally

PY=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin/python
REPO=/lhome/ific/d/dancon/grant-extraction
GOLD_DIR="$REPO/data/gold"
OUT_DIR="$REPO/runs/variant_a"

mkdir -p "$OUT_DIR"

for gold in 941269 894743 942439; do
    echo "=== $gold ==="
    "$PY" "$REPO/scripts/variant_A.py" "$GOLD_DIR/${gold}.json" --out "$OUT_DIR"
done