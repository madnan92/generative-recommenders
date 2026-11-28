#!/bin/bash
# Train HSTU Ultra (12 layers, full causal attention, 16,384 window, BF16) on
# KuaiRand-27K. Evaluates on the held-out users after every epoch and keeps
# one checkpoint, rewritten only when the chosen eval metric improves.
#
# usage: scripts/kuairand/train_27k.sh [gpu] [run_name]
#   gpu       GPU index, default 0
#   run_name  names the checkpoint directory and logs, default kuairand-27k-ultra-16k-bf16
#
# environment overrides:
#   CHECKPOINT_METRIC  accuracy | auc | ne | logloss   (default auc)
#   CHECKPOINT_TASK    task name, or empty for the mean over all tasks (default is_click)
#   NUM_EPOCHS         training epochs (default: train_loop.num_epochs in
#                      generative_recommenders/dlrm_v3/train/gin/kuairand_27k.gin, 5)
#   PYTHON             interpreter (default .venv/bin/python)
#
# Needs one 80 GB GPU, about 81 GB of host RAM and about 60 GB of free disk.
set -euo pipefail

GPU="${1:-0}"
RUN="${2:-kuairand-27k-ultra-16k-bf16}"
CHECKPOINT_METRIC="${CHECKPOINT_METRIC:-auc}"
CHECKPOINT_TASK="${CHECKPOINT_TASK-is_click}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
CKPT="$REPO/ckpts/$RUN"
LOG="$REPO/logs/kuairand/$RUN.log"
TIMING="$REPO/logs/kuairand/$RUN.jsonl"

cd "$REPO"
if [ ! -f data/KuaiRand-27K/data/processed_seqs.csv ]; then
  echo "missing data/KuaiRand-27K/data/processed_seqs.csv, run scripts/kuairand/preprocess_27k.sh first" >&2
  exit 1
fi
mkdir -p "$CKPT" "$(dirname "$LOG")"
rm -f "$TIMING" "$TIMING.summary.json"

ARGS=(
  --dataset kuairand-27k
  --mode train
  --hstu-ultra
  --dataset-path-prefix "$REPO"
  --checkpoint-path "$CKPT"
  --checkpoint-metric "$CHECKPOINT_METRIC"
  --timing-output "$TIMING"
)
if [ -n "$CHECKPOINT_TASK" ]; then
  ARGS+=(--checkpoint-task "$CHECKPOINT_TASK")
fi
if [ -n "${NUM_EPOCHS:-}" ]; then
  ARGS+=(--num-epochs "$NUM_EPOCHS")
fi

echo "log: $LOG"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -m generative_recommenders.dlrm_v3.train.train_ranker \
  "${ARGS[@]}" > "$LOG" 2>&1

echo "per-epoch eval:"
grep -E "epoch [0-9]+ eval" "$LOG" | sed "s/^INFO:[^:]*://" || true
echo "best checkpoint: $CKPT/best"
cat "$CKPT/best.json" 2>/dev/null || echo "no best.json written"
echo
