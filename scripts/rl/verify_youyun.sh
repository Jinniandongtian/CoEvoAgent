#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/SkillWeaver
PY=/root/autodl-tmp/sw-venv/bin/python
REPORT=deployment_reports/youyun
export DOCKER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source /root/autodl-tmp/youyun_env.sh
while ! grep -q SETUP_COMPLETE "$REPORT/setup-final.log" 2>/dev/null; do sleep 10; done
while ! grep -q MODEL_DOWNLOAD_COMPLETE "$REPORT/model.log" 2>/dev/null; do sleep 10; done
"$PY" -m scripts.rl.prepare_semantic_models
"$PY" -m pip check
"$PY" -m unittest discover -s tests -p 'test_rl*.py' -v
"$PY" scripts/rl/start_youyun_services.py
"$PY" -c 'from skillweaver.rl.train_webshop import kb_fingerprint; print("KB_SHA256",kb_fingerprint("configs/rl/frozen_atomic_v6/kb_post"))'
"$PY" -m skillweaver.rl.memory_probe --lengths 2048 --completion-tokens 384 --output "$REPORT/memory_probe.json"
bash scripts/rl/run_train.sh --smoke --max-new-tokens 384 --rollout-max-batch-tokens 32000 --rollout-batch-size 4 --rollout-concurrency 4 --backward-micro-batch 1 --output "$REPORT/train_smoke"
echo VERIFICATION_COMPLETE
