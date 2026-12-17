#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

export RM75_DEBUG=0

# 默认从当前 21 维 3 cm 阈值最佳模型（90% 成功 / 0 碰撞）启动新微调；
# 如需从头训练请移除 --init-from 参数。
INIT_MODEL="runs/RM75-v0__RM75-point-3cm-90p-v8__2__1792482897/RM75-point-3cm-90p-v8.best.cleanrl_model"
if [[ ! -f "$INIT_MODEL" ]]; then
  echo "Missing RM75 point initialization model: $INIT_MODEL" >&2
  exit 1
fi

.venv/bin/python scripts/train.py \
  --env-id RM75-v0 \
  --exp-name RM75-point-3cm-finetune \
  --total-timesteps 1500000 \
  --num-envs 1 \
  --learning-rate 1e-5 \
  --collision-penalty 45 \
  --initial-action-std 0.15 \
  --final-action-std 0.10 \
  --action-std-hold-fraction 0.20 \
  --eval-interval 50000 \
  --eval-episodes 100 \
  --eval-seed 20000 \
  --eval-max-collision-rate 0.10 \
  --eval-target-success 0.90 \
  --dist-success-thresh 0.03 \
  --checkpoint-interval 100000 \
  --init-from "$INIT_MODEL" \
  --track
