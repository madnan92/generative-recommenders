#!/bin/bash
# Compare three ways of cutting the history to 4,096 tokens against the full
# 16,384 window, inference only, on the KuaiRand-27K eval users whose sequence
# fills the window (data/KuaiRand-27K/eval_16k).
#
#   full_16k           newest 16,368 history items
#   recent_4k          newest 4,080
#   recent2k_random2k  newest 2,040 + 2,040 sampled from the rest of the window
#   recent2k_oldest2k  newest 2,040 + oldest 2,040 of the window
#   sla_16k            all 16,368, served with the semi-local attention mask
#
# usage: scripts/kuairand/baselines_4k_27k.sh [stage] [checkpoint]
#   stage  timing    LoadGen Server runs through dlrm_v3/inference/main.py
#          accuracy  AUC, NE, accuracy, logloss on the 10 held-out items
#          ranking   HR@K and NDCG@K against sampled negatives
#          all       the three stages in that order (default)
#
# environment overrides:
#   RUNS         timing runs per config (default 10)
#   TARGET_QPS   LoadGen Server target, users per second (default 40)
#   NUM_QUERIES  queries per timing run (default 4000)
#   ONLY         space-separated config names to run (default: all five)
#   SEEDS        seeds for recent2k_random2k in the accuracy stage (default "0 1 2")
#   OUT          results directory (default logs/kuairand/baselines_4k)
#   PYTHON       interpreter (default .venv/bin/python)
#
# Needs data/KuaiRand-27K/eval_16k (seq_len_sweep.py subset) and, for the
# ranking stage, negatives.npy and negatives_uniform.npy in that directory
# (seq_len_sweep.py negatives [--uniform]). Uses GPUs 0-7.
set -euo pipefail

STAGE="${1:-all}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT="$(realpath "${2:-$REPO/ckpts/kuairand-27k-ultra-16k-bf16-newest/best}")"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
OUT="${OUT:-$REPO/logs/kuairand/baselines_4k}"
DATA="$REPO/data/KuaiRand-27K/eval_16k"
RUNS="${RUNS:-10}"
read -r -a SEEDS <<< "${SEEDS:-0 1 2}"
CORES_PER_JOB=24
SMT_OFFSET=$(( $(nproc) / 2 ))
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

NAMES=(full_16k recent_4k recent2k_random2k recent2k_oldest2k sla_16k)
LENS=(16384 4096 4096 4096 16384)
SELECTIONS=(recent recent recent_random recent_oldest recent)
# sla_16k keeps all tokens and serves the checkpoint with the default
# semi-local attention mask (hstu_ultra_semi_local: window 256, last 256 full)
MAIN_FLAGS=("" "" "" "" "--semi-local-attention")
INFER_FLAGS=("" "" "" "" "--semi_local_attention")

# ONLY="sla_16k" limits every stage to the named configs
selected() {
  [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]
}

timing_one() {
  local gpu="$1" name="${NAMES[$1]}"
  local first=$(( gpu * CORES_PER_JOB )) last=$(( gpu * CORES_PER_JOB + CORES_PER_JOB - 1 ))
  local cpus="$first-$last,$(( first + SMT_OFFSET ))-$(( last + SMT_OFFSET ))"
  for run in $(seq 1 "$RUNS"); do
    local dir="$OUT/timing/$name/run_$run"
    mkdir -p "$dir"
    # LoadGen writes its logs to the working directory
    ( cd "$dir" && WORLD_SIZE=1 CUDA_VISIBLE_DEVICES="$gpu" taskset -c "$cpus" \
        "$PYTHON" -m generative_recommenders.dlrm_v3.inference.main \
        --dataset kuairand-27k --hstu-ultra --model-path "$CKPT" \
        --dataset-path-prefix "$DATA" --max-seq-len "${LENS[$gpu]}" \
        --uih-selection "${SELECTIONS[$gpu]}" ${MAIN_FLAGS[$gpu]} \
        --target-qps "${TARGET_QPS:-40}" --num-queries "${NUM_QUERIES:-4000}" \
        --results-path results.json > run.log 2>&1 ) \
      || echo "timing $name run $run failed, see $dir/run.log" >&2
  done
}

# score <gpu> <config index> <output stem> [extra flags]
score() {
  local gpu="$1" i="$2" stem="$3"
  shift 3
  mkdir -p "$(dirname "$stem")"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" "$REPO/infer_kuairand_27k.py" \
    --ckpt_path="$CKPT" --dataset_path_prefix="$DATA" \
    --max_seq_len="${LENS[$i]}" --uih_selection="${SELECTIONS[$i]}" \
    ${INFER_FLAGS[$i]} --output="$stem.json" "$@" > "$stem.log" 2>&1 \
    || echo "$stem failed, see $stem.log" >&2
}

stage_timing() {
  for i in "${!NAMES[@]}"; do
    if selected "${NAMES[$i]}"; then timing_one "$i" & fi
  done
  wait
}

stage_accuracy() {
  local gpu=0
  for i in "${!NAMES[@]}"; do
    selected "${NAMES[$i]}" || continue
    if [ "${SELECTIONS[$i]}" = recent_random ]; then
      for seed in "${SEEDS[@]}"; do
        score "$gpu" "$i" "$OUT/accuracy/${NAMES[$i]}_seed$seed" \
          --all_rows --uih_selection_seed="$seed" &
        gpu=$(( gpu + 1 ))
      done
    else
      score "$gpu" "$i" "$OUT/accuracy/${NAMES[$i]}" --all_rows &
      gpu=$(( gpu + 1 ))
    fi
  done
  wait
}

stage_ranking() {
  local gpu=0
  for negatives in negatives negatives_uniform; do
    for i in "${!NAMES[@]}"; do
      selected "${NAMES[$i]}" || continue
      score "$gpu" "$i" "$OUT/ranking/$negatives/${NAMES[$i]}" \
        --rank_negatives="$DATA/$negatives.npy" &
      gpu=$(( (gpu + 1) % 8 ))
    done
  done
  wait
}

case "$STAGE" in
  timing) stage_timing ;;
  accuracy) stage_accuracy ;;
  ranking) stage_ranking ;;
  all) stage_timing; stage_accuracy; stage_ranking ;;
  *) echo "stage must be timing, accuracy, ranking or all, got '$STAGE'" >&2; exit 1 ;;
esac
echo "results: $OUT"
