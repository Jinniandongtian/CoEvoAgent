#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp
REPO="$ROOT/SkillWeaver"
PY="$ROOT/sw-venv/bin/python"
cd "$REPO"
export PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=180
WHEEL="$ROOT/wheels/torch-2.1.2+cu118-cp310-cp310-linux_x86_64.whl"
while [ ! -f "$WHEEL" ]; do sleep 10; done
"$ROOT/sw-venv/bin/uv" pip install --python "$PY" "$WHEEL" -r scripts/rl/requirements-train.txt -r requirements.txt nvidia-cusparse-cu11==11.7.5.86 -c deployment_reports/youyun/original-constraints.txt --find-links "$ROOT/wheels" --index-url https://mirrors.aliyun.com/pypi/simple
while ! grep -q BROWSER_ARCHIVE_COMPLETE deployment_reports/youyun/browser-download.log 2>/dev/null; do sleep 10; done
"$PY" -m playwright install --with-deps --no-shell chromium
install -m 644 scripts/rl/youyun_env.sh "$ROOT/youyun_env.sh"
"$PY" - <<'PYENV'
from pathlib import Path
root = Path('/root/autodl-tmp/sw-venv')
d = root / 'lib/cuda-compat'
d.mkdir(exist_ok=True)
p = d / 'libcudart.so.11.0'
if not p.exists():
    p.symlink_to(next((root / 'lib/python3.10/site-packages/torch/lib').glob('libcudart-*.so.11.0')))
p = root / 'bin/activate'
s = p.read_text()
if 'youyun_env.sh' not in s:
    p.write_text(s + '\n. /root/autodl-tmp/youyun_env.sh\n')
PYENV
source "$ROOT/youyun_env.sh"
"$PY" -m pip check
"$PY" -m pip freeze > deployment_reports/youyun/requirements.lock
"$PY" -m scripts.rl.prepare_semantic_models --download
echo SETUP_COMPLETE
