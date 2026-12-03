#!/bin/bash
# Sweep the history length of the MLPerf DLRMv3 accuracy test
# (sampled-streaming-100b): each run keeps the newest N history items per
# request and records accuracy and the latency breakdown.
#
# usage: scripts/dlrm_v3/seq_len_sweep_streaming_100b.sh [gpus] [lengths]
#   gpus     comma-separated GPU indices, one run per GPU at a time
#            (default 4,5,6,7)
#   lengths  history lengths, longest first
#            (default "8000 7000 6000 5000 4000 3000 2000 1000")
#
# Set PACKED_ITEM_ROWS (see scripts/dlrm_v3/pack_item_rows.py) when the host
# cannot keep the item rows in the page cache.
#
# Results: logs/dlrm_v3/seq_len_sweep/uih_<N>/. Summarize with
#   scripts/dlrm_v3/seq_len_sweep_summary.py
set -uo pipefail

GPUS="${1:-4,5,6,7}"
LENGTHS="${2:-8000 7000 6000 5000 4000 3000 2000 1000}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="${ROOT:-$REPO/logs/dlrm_v3/seq_len_sweep}"
IFS=, read -r -a GPU_LIST <<< "$GPUS"
read -r -a LENGTH_LIST <<< "$LENGTHS"

for g in "${!GPU_LIST[@]}"; do
  (
    for i in "${!LENGTH_LIST[@]}"; do
      if [ $((i % ${#GPU_LIST[@]})) -eq "$g" ]; then
        n="${LENGTH_LIST[$i]}"
        MAX_HISTORY="$n" OUT="$ROOT/uih_$n" \
          "$REPO/scripts/dlrm_v3/accuracy_streaming_100b.sh" "${GPU_LIST[$g]}" \
          > /dev/null || echo "uih_$n failed, see $ROOT/uih_$n/run.log"
        echo "uih_$n done"
      fi
    done
  ) &
done
wait
