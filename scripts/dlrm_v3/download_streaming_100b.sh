#!/bin/bash
# Download the MLPerf DLRMv3 sampled dataset and trained checkpoint with the
# MLCommons R2 downloader (see generative_recommenders/dlrm_v3/inference/README.md).
#
# usage: scripts/dlrm_v3/download_streaming_100b.sh [dataset|checkpoint|all]
#   dataset     about 31 GB, to data/streaming-100b/sampled_data/
#   checkpoint  about 1,045 GB, to ckpts/dlrm-v3-streaming-100b/
#   all         both, dataset first (default)
#
# Downloads resume when rerun, and every file is checked against its md5.
set -euo pipefail

WHAT="${1:-all}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DOWNLOADER=https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh
METADATA=https://inference.mlcommons-storage.org/metadata

fetch() {  # fetch <metadata name> <target directory> <parallel files>
  mkdir -p "$2"
  bash <(curl -s "$DOWNLOADER") -d "$2" -j "$3" "$METADATA/$1.uri"
}

case "$WHAT" in
  dataset) fetch dlrm-v3-dataset "$REPO/data/streaming-100b" 2 ;;
  checkpoint) fetch dlrm-v3-checkpoint "$REPO/ckpts/dlrm-v3-streaming-100b" 8 ;;
  all)
    fetch dlrm-v3-dataset "$REPO/data/streaming-100b" 2
    fetch dlrm-v3-checkpoint "$REPO/ckpts/dlrm-v3-streaming-100b" 8
    ;;
  *) echo "expected dataset, checkpoint or all, got '$WHAT'" >&2; exit 1 ;;
esac
