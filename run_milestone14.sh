#!/usr/bin/env bash
set -euo pipefail
cd /home/pyjama/pokewars
CUDA_EXTRA_DIRS=$(find /home/pyjama/pokewars/cuda_extra -name "*.so*" -printf "%h\n" | sort -u | paste -sd ":" -)
export LD_LIBRARY_PATH="${CUDA_EXTRA_DIRS}:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /home/pyjama/pokewars-venv/bin/python3 -u milestone14_polar_council_v14.py
