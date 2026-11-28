#!/bin/bash
# Sweep the request sequence length of the MLPerf LoadGen benchmark
# (generative_recommenders/dlrm_v3/inference/main.py) on KuaiRand-27K.
#
# Uses only the eval users whose sequence fills the 16,384 window
# (data/KuaiRand-27K/eval_16k, built by seq_len_sweep.py subset), so every
# request is exactly the swept length. One GPU per length, runs in sequence
# on that GPU, each length pinned to its own 24 cores.
#
# usage: scripts/kuairand/sweep_seq_len_27k.sh [checkpoint]
#
# environment overrides:
#   SEQ_LENS     lengths to sweep (default "1024 2048 4096 8192 12288 16384")
#   RUNS         runs per length (default 10)
#   TARGET_QPS   LoadGen Server target, users per second (default 40)
#   NUM_QUERIES  queries per run (default 4000)
#   OUT          results directory (default logs/kuairand/seqlen_sweep)
#   PYTHON       interpreter (default .venv/bin/python)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT="$(realpath "${1:-$REPO/ckpts/kuairand-27k-ultra-16k-bf16-newest/best}")"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
OUT="${OUT:-$REPO/logs/kuairand/seqlen_sweep}"
DATA="$REPO/data/KuaiRand-27K/eval_16k"
read -r -a SEQ_LENS <<< "${SEQ_LENS:-1024 2048 4096 8192 12288 16384}"
RUNS="${RUNS:-10}"
CORES_PER_JOB=24
SMT_OFFSET=$(( $(nproc) / 2 ))

if [ ! -f "$DATA/data/KuaiRand-27K/data/processed_seqs.csv" ]; then
  echo "missing $DATA, run: scripts/kuairand/seq_len_sweep.py subset" >&2
  exit 1
fi

sweep_one() {
  local gpu="$1" len="$2"
  local first=$(( gpu * CORES_PER_JOB )) last=$(( gpu * CORES_PER_JOB + CORES_PER_JOB - 1 ))
  local cpus="$first-$last,$(( first + SMT_OFFSET ))-$(( last + SMT_OFFSET ))"
  for run in $(seq 1 "$RUNS"); do
    local dir="$OUT/len_$len/run_$run"
    mkdir -p "$dir"
    # LoadGen writes its logs to the working directory
    ( cd "$dir" && WORLD_SIZE=1 CUDA_VISIBLE_DEVICES="$gpu" \
        PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" taskset -c "$cpus" \
        "$PYTHON" -m generative_recommenders.dlrm_v3.inference.main \
        --dataset kuairand-27k --hstu-ultra --model-path "$CKPT" \
        --dataset-path-prefix "$DATA" --max-seq-len "$len" \
        --target-qps "${TARGET_QPS:-40}" --num-queries "${NUM_QUERIES:-4000}" \
        --results-path results.json > run.log 2>&1 ) \
      || echo "len $len run $run failed, see $dir/run.log" >&2
  done
}

for i in "${!SEQ_LENS[@]}"; do
  sweep_one "$i" "${SEQ_LENS[$i]}" &
done
wait
echo "results: $OUT"
