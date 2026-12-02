#!/bin/bash
set -uo pipefail

PY=/lhome/ific/d/dancon/.conda/envs/grant-extract/bin/python

hostname
echo "python: $PY"
"$PY" -c "import sys, torch, transformers; print(sys.executable); print('torch', torch.__version__, '| transformers', transformers.__version__)"
ls -l /lhome/ific/d/dancon/LLModels/Qwen2.5-7B-Instruct/config.json
"$PY" -c "import sys; print('executable:', sys.executable); print('prefix:', sys.prefix); print('path:'); [print(' ', p) for p in sys.path]"
"$PY" -m pip list 2>&1 | grep -iE 'torch|transformers' || echo "no torch/transformers in pip list"
ls -l /lhome/ific/d/dancon/.conda/envs/grant-extract/lib/python*/site-packages/ | head -20