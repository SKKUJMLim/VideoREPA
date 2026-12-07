#!/usr/bin/env bash
# GPU0-only runtime continuation; frozen method/protocol files stay intact.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
exec T2V_cogvideox/bin/python -u inference/scripts/run_st_jepa_gpu0_only.py \
  --output runs/5b-st-jepa-score-full-20261203
