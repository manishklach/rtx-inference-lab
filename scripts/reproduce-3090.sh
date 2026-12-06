#!/usr/bin/env bash
# Start from runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m venv --system-site-packages .venv
py=.venv/bin/python
"$py" -c 'import sys, torch; assert sys.version_info[:2] == (3,12) and torch.__version__.startswith("2.8.0+cu128") and torch.cuda.is_available(), "Expected Python 3.12, CUDA PyTorch 2.8.0+cu128 and a visible GPU"'
"$py" -m pip install -c constraints/rtx3090-http.txt 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl' '.[serve]'
exec .venv/bin/rtx-lab reproduce-gpu "$@"
