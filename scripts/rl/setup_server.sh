#!/usr/bin/env bash
set -euo pipefail
ROOT="${SW_TRAIN_ROOT:-/root/autodl-tmp}"
REPO="$ROOT/SkillWeaver"
/root/miniconda3/bin/python -m venv --system-site-packages "$ROOT/sw-venv"
PY="$ROOT/sw-venv/bin/python"
export PIP_NO_CACHE_DIR=1
export PIP_DEFAULT_TIMEOUT=600
if compgen -G "$ROOT/wheels/*.whl" >/dev/null; then
  "$PY" -m pip install --no-deps "$ROOT"/wheels/*.whl
fi
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r "$REPO/scripts/rl/requirements-train.txt" -r "$REPO/requirements.txt"
"$PY" -m playwright install --with-deps --no-shell chromium
"$PY" -m pip check
"$PY" -m pip freeze > "$REPO/configs/rl/server-requirements.lock"
echo SETUP_COMPLETE
