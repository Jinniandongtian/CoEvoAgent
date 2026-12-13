#!/usr/bin/env bash
set -euo pipefail
ROOT="${SW_TRAIN_ROOT:-/root/autodl-tmp}"
cd "$ROOT/SkillWeaver"
while true; do
  if grep -q SETUP_COMPLETE "$ROOT/setup.log" && grep -q MODEL_DOWNLOAD_COMPLETE "$ROOT/model-download-parallel.log"; then break; fi
  if ! pgrep -f '^/root/miniconda3/bin/python /root/autodl-tmp/SkillWeaver/scripts/rl/download_model.py$' >/dev/null && ! grep -q MODEL_DOWNLOAD_COMPLETE "$ROOT/model-download-parallel.log"; then
    echo 'ERROR: model download exited without completion'; exit 1
  fi
  if ! pgrep -f '^bash /root/autodl-tmp/SkillWeaver/scripts/rl/setup_server.sh$' >/dev/null && ! grep -q SETUP_COMPLETE "$ROOT/setup.log"; then
    echo 'ERROR: environment installation exited without completion'; exit 1
  fi
  sleep 20
done
exec bash scripts/rl/verify_server.sh
