#!/bin/bash
set -euo pipefail

PY=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin/python
export USE_HUB_KERNELS=0

"$PY" /lhome/ific/d/dancon/grant-extraction/scripts/qwen_smoke_test.py