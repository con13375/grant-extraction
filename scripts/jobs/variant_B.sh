#!/bin/bash
set -euo pipefail

export USE_HUB_KERNELS=0

PY=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin/python
REPO=/lhome/ific/d/dancon/grant-extraction
GOLD_DIR="$REPO/data/gold"
CORPUS="$REPO/data/corpus/corpus.jsonl"
PROMPT="extract_v2.txt"
PROMPT_STEM="${PROMPT%.txt}"
K=1
OUT_DIR="$REPO/runs/variant_b/$PROMPT_STEM/k${K}"

mkdir -p "$OUT_DIR"

for gold in 941264 941269 894743 942439; do
    echo "=== $gold (k=$K, prompt=$PROMPT) ==="
    "$PY" "$REPO/scripts/variant_B.py" \
        "$GOLD_DIR/${gold}.json" \
        --corpus "$CORPUS" \
        --k "$K" \
        --prompt-version "$PROMPT" \
        --out "$OUT_DIR" \
        --filter-doc
done

echo "done: k=$K prompt=$PROMPT -> $OUT_DIR"
