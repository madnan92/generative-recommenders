#!/usr/bin/env python3
"""History and candidate statistics of the MLPerf DLRMv3 accuracy-mode requests.

Walks the same requests inference/main.py scores with --compute-eval on
sampled-streaming-100b: for each inference timestamp, the first
int(requests_in_timestamp * run.dataset_percentage) requests.

  .venv/bin/python scripts/dlrm_v3/request_stats.py --output logs/dlrm_v3/request_stats.json
"""

import argparse
import json
import os
from typing import Dict, List

import gin
import numpy as np
from generative_recommenders.dlrm_v3.configs import (
    get_embedding_table_config,
    get_hstu_configs,
)
from generative_recommenders.dlrm_v3.datasets.utils import json_loads, maybe_truncate_seq
from generative_recommenders.dlrm_v3.utils import get_dataset

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET = "sampled-streaming-100b"
GIN = os.path.join(REPO, "generative_recommenders/dlrm_v3/inference/gin/streaming_100b.gin")
PERCENTILES = (0, 1, 10, 25, 50, 75, 90, 99, 100)


def _summary(values: List[int]) -> Dict[str, float]:
    array = np.asarray(values)
    out = {f"p{q}": float(np.percentile(array, q)) for q in PERCENTILES}
    out["mean"] = float(array.mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path-prefix", default=REPO)
    parser.add_argument("--dataset-percentage", type=float, help="default: the gin value")
    parser.add_argument("--output", default="")
    parser.add_argument(
        "--history-lengths-output",
        default="",
        help=".npy of the untruncated history length of each request",
    )
    parser.add_argument("--item-ids-output", default="", help=".npy of the distinct item ids looked up")
    args = parser.parse_args()

    with open(GIN) as f:
        percentage = args.dataset_percentage
        for line in f:
            if percentage is None and line.startswith("run.dataset_percentage"):
                percentage = float(line.split("=")[1])
    assert percentage is not None

    hstu_config = get_hstu_configs(DATASET)
    hstu_config.max_num_candidates = hstu_config.max_num_candidates_inference
    dataset_class, kwargs = get_dataset(DATASET, args.dataset_path_prefix)
    ds = dataset_class(
        hstu_config=hstu_config,
        embedding_config=get_embedding_table_config(DATASET),
        is_inference=False,
        **kwargs,
    )
    ds.is_inference = True
    max_uih_len = ds._max_uih_len
    num_items = get_embedding_table_config(DATASET)["item_id"].num_embeddings
    max_candidates = hstu_config.max_num_candidates

    per_ts = {}
    raw_history, kept_history, candidates, positives, tokens = [], [], [], [], []
    item_ids = []
    ids_changed = 0
    for ts in range(ds.train_ts, ds.total_ts):
        ds.set_ts(ts)
        num_requests = int(ds.ts_to_users_cumsum[ts][-1] * percentage)
        ts_raw = []
        for idx in range(num_requests):
            data = ds.iloc(idx)
            uih = json_loads(data.uih_item_ids)
            cand = json_loads(data.candidate_item_ids)
            ratings = json_loads(data.candidate_ratings)
            kept = maybe_truncate_seq(uih, max_uih_len)
            cand = maybe_truncate_seq(cand, max_candidates)
            ratings = maybe_truncate_seq(ratings, max_candidates)
            ts_raw.append(len(uih))
            raw_history.append(len(uih))
            kept_history.append(len(kept))
            candidates.append(len(cand))
            positives.append(sum(r >= 3.5 for r in ratings))
            tokens.append(len(kept) + len(cand) + 1)
            # Ids as the model looks them up: load_item builds one tensor from
            # ints and float ratings, so ids are rounded to float32 precision.
            uih_kjt, cand_kjt = ds.load_item(data, max_candidates)
            looked_up = np.concatenate(
                [
                    uih_kjt["item_id"].values().numpy(),
                    cand_kjt["item_candidate_id"].values().numpy(),
                ]
            )
            assert looked_up.size == len(kept) + len(cand)
            # The sparse module clamps ids to the table (model_family.py).
            looked_up = np.minimum(looked_up, num_items - 1)
            ids_changed += int((looked_up != np.asarray(kept + cand)).sum())
            item_ids.append(looked_up)
        per_ts[ts] = {
            "requests_in_dataset": ds.ts_to_users_cumsum[ts][-1],
            "requests_scored": num_requests,
            "raw_history_mean": float(np.mean(ts_raw)),
            "raw_history_max": int(np.max(ts_raw)),
        }
        print(ts, per_ts[ts], flush=True)

    all_ids = np.concatenate(item_ids)
    distinct = np.unique(all_ids)
    result = {
        "dataset": DATASET,
        "dataset_percentage": percentage,
        "model_max_seq_len": hstu_config.max_seq_len,
        "max_history_items": max_uih_len,
        "max_candidates": max_candidates,
        "num_requests": len(raw_history),
        "per_timestamp": per_ts,
        "raw_history_items": _summary(raw_history),
        "kept_history_items": _summary(kept_history),
        "requests_truncated": int(sum(r > max_uih_len for r in raw_history)),
        "candidates": _summary(candidates),
        "positive_label_share": float(sum(positives) / sum(candidates)),
        "tokens_per_request": _summary(tokens),
        "item_lookups": int(all_ids.size),
        "item_lookups_changed_by_float32": ids_changed,
        "distinct_item_ids": int(distinct.size),
        "item_id_min": int(distinct.min()),
        "item_id_max": int(distinct.max()),
    }
    print(json.dumps(result, indent=2))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
    if args.history_lengths_output:
        np.save(args.history_lengths_output, np.asarray(raw_history, dtype=np.int64))
    if args.item_ids_output:
        np.save(args.item_ids_output, distinct)


if __name__ == "__main__":
    main()
