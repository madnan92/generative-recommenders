#!/bin/bash
# Run the MLPerf LoadGen benchmark (generative_recommenders/dlrm_v3/inference/main.py)
# on a KuaiRand-27K HSTU Ultra checkpoint.
#
# usage: scripts/kuairand/infer_27k.sh [mode] [gpu] [checkpoint]
#   mode        eval  accuracy mode: scores the held-out users once, then
#                     computes is_click AUC, NE, logloss and accuracy (default)
#               perf  performance mode: Server scenario over all users
#   gpu         GPU index, default 0
#   checkpoint  checkpoint directory, default ckpts/kuairand-27k-ultra-16k-bf16/best
#
# environment overrides:
#   TARGET_QPS  LoadGen target for perf mode, in users per second (default 60)
#   BATCH_SIZE  inference batch size (default: gin, 16)
#   OUT         results directory (default logs/kuairand/mlperf_27k_<mode>)
#   PYTHON      interpreter (default .venv/bin/python)
#
# Needs mlperf_loadgen, built once from the vendored source:
#   cd generative_recommenders/dlrm_v3/inference/thirdparty/loadgen
#   CFLAGS="-std=c++14 -O3" uv pip install --python <repo>/.venv/bin/python .
#   git checkout -- .
set -euo pipefail

MODE="${1:-eval}"
GPU="${2:-0}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT="$(realpath "${3:-$REPO/ckpts/kuairand-27k-ultra-16k-bf16/best}")"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
OUT="${OUT:-$REPO/logs/kuairand/mlperf_27k_$MODE}"

ARGS=(
  --dataset kuairand-27k
  --hstu-ultra
  --model-path "$CKPT"
  --dataset-path-prefix "$REPO"
  --results-path results.json
)
case "$MODE" in
  eval) ARGS+=(--compute-eval) ;;
  perf) ARGS+=(--target-qps "${TARGET_QPS:-60}") ;;
  *) echo "mode must be eval or perf, got '$MODE'" >&2; exit 1 ;;
esac
if [ -n "${BATCH_SIZE:-}" ]; then
  ARGS+=(--batch-size "$BATCH_SIZE")
fi
if [ ! -f "$CKPT/non_sparse.ckpt" ]; then
  echo "no checkpoint at $CKPT" >&2
  exit 1
fi

mkdir -p "$OUT"
cd "$OUT"  # LoadGen writes its logs to the working directory
echo "results: $OUT"
WORLD_SIZE=1 CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" -m generative_recommenders.dlrm_v3.inference.main "${ARGS[@]}" > run.log 2>&1

grep -E "main:(TestScenario|prediction|sparse|dense)" run.log || true
if [ "$MODE" = eval ]; then
  PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON" -m generative_recommenders.dlrm_v3.inference.accuracy \
    --path mlperf_log_accuracy.json --dataset kuairand-27k \
    --results-path accuracy.json > accuracy.log 2>&1
  cat accuracy.json
  echo
else
  cat mlperf_log_summary.txt
fi
