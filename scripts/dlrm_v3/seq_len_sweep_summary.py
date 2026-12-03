#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyre-unsafe

"""
Tabulate the runs of scripts/dlrm_v3/seq_len_sweep_streaming_100b.sh:
accuracy and latency breakdown per history length.

  python scripts/dlrm_v3/seq_len_sweep_summary.py \
    --output logs/dlrm_v3/seq_len_sweep/summary.json
"""

import argparse
import json
import os
import re

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANDIDATES = 2048
STAGES = ("batching", "sparse", "dense", "prediction", "total")


def _load(path):
    with open(path) as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=f"{REPO}/logs/dlrm_v3/seq_len_sweep")
    parser.add_argument(
        "--history-lengths",
        default=f"{REPO}/logs/dlrm_v3/request_history_lengths.npy",
        help="from request_stats.py --history-lengths-output",
    )
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    raw = (
        np.load(args.history_lengths)
        if os.path.exists(args.history_lengths)
        else None
    )
    rows = []
    for name in sorted(os.listdir(args.root)):
        match = re.fullmatch(r"uih_(\d+)", name)
        run = os.path.join(args.root, name)
        if not match or not os.path.exists(f"{run}/accuracy.json"):
            continue
        cap = int(match.group(1))
        results = _load(f"{run}/results.json")
        accuracy = _load(f"{run}/accuracy.json")
        row = {
            "max_history": cap,
            "max_seq_len": results["max_seq_len"],
            "requests": int(accuracy["metric/lifetime_gauc_num_samples/rating"]),
            "ne": accuracy["metric/lifetime_ne/rating"],
            "accuracy": accuracy["metric/lifetime_accuracy/rating"],
            "auc": accuracy["metric/lifetime_gauc/rating"],
            "batches": results["good"],
            "run_s": results["took"],
        }
        for stage in STAGES:
            for stat in ("mean", "p50", "p99"):
                row[f"{stage}_{stat}_s"] = results["timing_s"][stage][stat]
        if raw is not None:
            kept = np.minimum(raw, cap)
            row["mean_history"] = float(kept.mean())
            row["mean_tokens"] = float(kept.mean()) + CANDIDATES + 1
            row["requests_truncated_share"] = float((raw > cap).mean())
        rows.append(row)
    rows.sort(key=lambda r: r["max_history"])

    print("| history cap | NE | accuracy | AUC | sparse ms | dense ms | batching ms |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['max_history']:,} | {r['ne']:.3%} | {r['accuracy']:.3%} "
            f"| {r['auc']:.3%} | {r['sparse_mean_s'] * 1e3:.1f} "
            f"| {r['dense_mean_s'] * 1e3:.1f} | {r['batching_mean_s'] * 1e3:.1f} |"
        )
    if args.output:
        with open(args.output, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
