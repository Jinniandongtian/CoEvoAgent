#!/usr/bin/env bash
# Fixed π1 + KB0. The training process writes checkpoint_selection.json.
set -euo pipefail
exec bash "$(dirname "$0")/run_train.sh" \
  --config configs/rl/joint_webshop.json \
  --manifest configs/rl/webshop_v1/split_manifest_v3.json \
  --init-adapter logs/rl_grpo_v2_384_oom_retry/checkpoints/round_020/adapter \
  --kb-prefix configs/rl/frozen_atomic_v6/kb_post \
  --max-new-tokens 384 --learning-rate 4e-6 \
  --output logs/rl_pi1_kb0_inner_step_v1 "$@"
