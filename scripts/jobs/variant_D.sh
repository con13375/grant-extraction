#!/bin/bash
set -euo pipefail
export USE_HUB_KERNELS=0
export PATH=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin:$PATH
PY=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin/python
REPO=/lhome/ific/d/dancon/grant-extraction
ADAPTER="$REPO/runs/variant_c_augmented/lora-adapter"
OUT="$REPO/runs/variant_d/eval"
mkdir -p "$OUT"
"$PY" "$REPO/scripts/ragsft/variant_D.py" \
    "$REPO/data/gold/942439.json" \
    --adapter "$ADAPTER" \
    --corpus "$REPO/data/corpus/corpus.jsonl" \
    --k 1 --filter-doc \
    --out "$OUT"