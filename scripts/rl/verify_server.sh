#!/usr/bin/env bash
set -euo pipefail
ROOT="${SW_TRAIN_ROOT:-/root/autodl-tmp}"
cd "$ROOT/SkillWeaver"
PY="$ROOT/sw-venv/bin/python"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p deployment_reports
"$PY" -m pip check
"$PY" -m unittest discover -s tests -p 'test_rl*.py' -v
"$PY" -m skillweaver.rl.memory_probe --lengths 2048,4096,8192 --output deployment_reports/memory_probe.json
"$PY" -m uvicorn benchmarks.webshop_server:app --host 127.0.0.1 --port 8003 > deployment_reports/webshop.log 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
for i in {1..30}; do
  if curl --noproxy '*' -fsS http://127.0.0.1:8003/__webshop/tasks?split=train > /dev/null; then break; fi
  sleep 1
done
bash scripts/rl/run_train.sh --smoke --output deployment_reports/webshop_smoke --max-context 8192
"$PY" -m pip freeze > configs/rl/server-requirements.lock
echo VERIFICATION_COMPLETE
