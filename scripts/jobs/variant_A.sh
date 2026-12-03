#!/bin/bash
set -euo pipefail

export USE_HUB_KERNELS=0

PY=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin/python
REPO=/lhome/ific/d/dancon/grant-extraction
GOLD_DIR="$REPO/data/gold"
OUT_ROOT="$REPO/runs/variant_a"

PAD="${1:?usage: run_variant_a_all.sh <pad> [prompt_version]}"
PROMPT="${2:-extract_v1.txt}"
PROMPT_STEM="${PROMPT%.txt}"
OUT_DIR="$OUT_ROOT/$PROMPT_STEM/pad${PAD}"
mkdir -p "$OUT_DIR"

for gold in 941264 941269 894743 942439; do
    echo "=== $gold (pad=$PAD, prompt=$PROMPT) ==="
    "$PY" "$REPO/scripts/variant_A.py" \
        "$GOLD_DIR/${gold}.json" \
        --pad "$PAD" \
        --prompt-version "$PROMPT" \
        --out "$OUT_DIR"
done

echo "done: pad=$PAD prompt=$PROMPT -> $OUT_DIR"