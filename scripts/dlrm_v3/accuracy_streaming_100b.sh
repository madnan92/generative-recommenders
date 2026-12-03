#!/bin/bash
# MLPerf DLRMv3 accuracy test on the sampled-streaming-100b dataset
# (generative_recommenders/dlrm_v3/inference/README.md, "Accuracy test").
#
# usage: scripts/dlrm_v3/accuracy_streaming_100b.sh [gpus] [checkpoint]
#   gpus        comma-separated GPU indices, default 0,1,2,3
#   checkpoint  checkpoint directory, default ckpts/dlrm-v3-streaming-100b
#
# environment overrides:
#   MMAP_SPARSE  1 reads item_id rows from the checkpoint files per lookup
#                (default); 0 loads the 931 GiB table into memory as the
#                reference does
#   PACKED_ITEM_ROWS  directory from scripts/dlrm_v3/pack_item_rows.py; item
#                rows found there are read from it instead of the checkpoint
#   MAX_HISTORY  keep only the newest N history items per request
#                (default: no cap, up to 14,335)
#   OUT          results directory (default logs/dlrm_v3/streaming_100b_accuracy)
#   PYTHON       interpreter (default .venv/bin/python)
#
# Needs the dataset and checkpoint from scripts/dlrm_v3/download_streaming_100b.sh.
# Reference values: NE 86.687%, accuracy 69.651%, AUC 78.663%.
set -euo pipefail

GPUS="${1:-0,1,2,3}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT="$(realpath "${2:-$REPO/ckpts/dlrm-v3-streaming-100b}")"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
OUT="${OUT:-$REPO/logs/dlrm_v3/streaming_100b_accuracy}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

ARGS=(
  --dataset sampled-streaming-100b
  --compute-eval
  --model-path "$CKPT"
  --dataset-path-prefix "$REPO"
  --results-path results.json
)
if [ "${MMAP_SPARSE:-1}" = 1 ]; then
  ARGS+=(--mmap-sparse)
fi
if [ -n "${PACKED_ITEM_ROWS:-}" ]; then
  ARGS+=(--packed-item-rows "$PACKED_ITEM_ROWS")
fi
if [ -n "${MAX_HISTORY:-}" ]; then
  # tokens = 1 user token + history + 2,048 candidates
  ARGS+=(--max-seq-len "$((MAX_HISTORY + 2049))")
fi
IFS=, read -r -a GPU_LIST <<< "$GPUS"

mkdir -p "$OUT"
cd "$OUT"  # LoadGen writes its logs to the working directory
echo "results: $OUT"
WORLD_SIZE="${#GPU_LIST[@]}" CUDA_VISIBLE_DEVICES="$GPUS" \
  "$PYTHON" -m generative_recommenders.dlrm_v3.inference.main "${ARGS[@]}" > run.log 2>&1
"$PYTHON" -m generative_recommenders.dlrm_v3.inference.accuracy \
  --path mlperf_log_accuracy.json --dataset sampled-streaming-100b \
  --results-path accuracy.json > accuracy.log 2>&1
cat accuracy.json
echo
