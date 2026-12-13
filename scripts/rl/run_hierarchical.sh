#!/usr/bin/env bash
set -euo pipefail
ROOT="${SW_TRAIN_ROOT:-/root/autodl-tmp}"
if [ -f "$ROOT/youyun_env.sh" ]; then source "$ROOT/youyun_env.sh"; fi
cd "$ROOT/SkillWeaver"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 DOCKER=1
exec "$ROOT/sw-venv/bin/python" -m skillweaver.rl.hierarchical_pipeline "$@"
