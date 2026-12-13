#!/usr/bin/env bash
set -euo pipefail
ROOT="${SW_TRAIN_ROOT:-/root/autodl-tmp}"
if [ -f "$ROOT/youyun_env.sh" ]; then source "$ROOT/youyun_env.sh"; fi
cd "$ROOT/SkillWeaver"
export DOCKER=1
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="$ROOT/sw-venv/bin/python"
if [ -z "${SW_BROWSER_EXECUTABLE:-}" ]; then
  SW_BROWSER_EXECUTABLE=$("$PY" -c 'from playwright.sync_api import sync_playwright; p=sync_playwright().start(); print(p.chromium.executable_path); p.stop()')
  export SW_BROWSER_EXECUTABLE
fi
"$PY" -m skillweaver.rl.train_outer_webshop \
  --manifest configs/rl/webshop_v1/split_manifest_v3.json \
  --kb-prefix configs/rl/frozen_atomic_v6/kb_post \
  --outer-rounds 8 \
  --explore-tasks-per-round 3 \
  --feedback-batch-size 24 \
  --eval-batch-size 12 \
  --eval-concurrency 12 \
  --eval-max-batch-tokens 32000 "$@"
