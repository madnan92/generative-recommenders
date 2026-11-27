#!/bin/bash
# Build data/KuaiRand-27K/data/processed_seqs.csv (one row per user).
#
# usage: scripts/kuairand/preprocess_27k.sh
#
# Downloads and extracts the 24 GB archive only when the four standard logs
# are missing. Needs about 80 GB of host RAM and takes about 12 minutes once
# the logs are on disk.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
LOG="$REPO/logs/kuairand/preprocess_27k.log"

cd "$REPO"  # the preprocessor resolves data/ against the working directory
mkdir -p "$(dirname "$LOG")"
"$PYTHON" generative_recommenders/dlrm_v3/preprocess_public_data.py \
  --dataset kuairand-27k 2>&1 | tee "$LOG"
ls -la data/KuaiRand-27K/data/processed_seqs.csv
