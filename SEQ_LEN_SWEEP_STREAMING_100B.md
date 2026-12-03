# DLRMv3 history length sweep (MLPerf `sampled-streaming-100b`)

Run on 2026-12-02, one H100 80GB per run (GPUs 4 to 7), torch 2.14.1+cu130, published 1 TB checkpoint. Baseline and setup: `MLPERF_DLRMV3_REPRO.md`.

Same accuracy test, with each request capped to its newest N history items. All 2,048 candidates are always kept, so tokens per request = 1 + history + 2,048.

Result: accuracy is flat from 3,000 items up. Cutting the history from about 6,700 items to 3,000 halves the latency per batch and changes no metric by more than 0.003 percentage points.

## 1. Accuracy

| History cap | Mean history kept | Requests truncated | NE | Accuracy | AUC | AUC vs 8k (points) |
|---|---|---|---|---|---|---|
| 1,000 | 1,000 | 100% | 86.749% | 69.619% | 78.626% | -0.036 |
| 2,000 | 2,000 | 100% | 86.686% | 69.645% | 78.661% | -0.002 |
| 3,000 | 3,000 | 100% | 86.685% | 69.649% | 78.663% | 0.000 |
| 4,000 | 4,000 | 100% | 86.687% | 69.651% | 78.663% | 0.000 |
| 5,000 | 5,000 | 99.96% | 86.689% | 69.652% | 78.663% | 0.000 |
| 6,000 | 5,980 | 91.5% | 86.688% | 69.652% | 78.663% | 0.000 |
| 7,000 | 6,621 | 29.2% | 86.688% | 69.650% | 78.663% | 0.000 |
| 8,000 | 6,716 | 0.63% | 86.688% | 69.650% | 78.663% | reference point |

- Every row scores the same 34,994 requests and passes the MLPerf 99% bands (NE 85.820% to 87.554%, accuracy at least 68.954%, AUC at least 77.876%).
- The 8,000 row equals the uncapped run (`MLPERF_DLRMV3_REPRO.md`, section 1) in all three metrics.
- Only the 1,000 cap shows a loss: AUC -0.036 points, NE +0.062 points.
- This fits how the data is generated (see `DLRMV3_MODEL.md`, section 5): a label depends on which of the user's 4 categories the candidate is in and on the item's own quality. A few thousand recent ratings are enough to learn the user's 4 category preferences; older items add nothing.

## 2. Latency per batch of 10 requests

Mean, with p50 and p99 in brackets, in milliseconds. One H100 per run.

| History cap | Mean tokens per request | Sparse (CPU) | Dense (GPU) | Batching | Sum of means | Scoring time for 34,994 requests |
|---|---|---|---|---|---|---|
| 1,000 | 3,049 | 91 (76 / 397) | 19.9 (18.6 / 44.7) | 2.0 | 113 | 393 s |
| 2,000 | 4,049 | 95 (91 / 170) | 26.9 (23.2 / 57.7) | 1.9 | 123 | 430 s |
| 3,000 | 5,049 | 112 (106 / 225) | 29.1 (28.3 / 46.3) | 2.6 | 144 | 498 s |
| 4,000 | 6,049 | 187 (172 / 374) | 34.3 (33.4 / 64.3) | 4.6 | 226 | 792 s |
| 5,000 | 7,049 | 199 (133 / 498) | 37.8 (36.7 / 63.3) | 3.6 | 240 | 847 s |
| 6,000 | 8,029 | 160 (137 / 535) | 48.7 (45.0 / 101.6) | 29.3 | 238 | 751 s |
| 7,000 | 8,670 | 221 (152 / 522) | 50.5 (48.3 / 93.8) | 28.1 | 300 | 980 s |
| 8,000 | 8,765 | 218 (153 / 515) | 50.4 (49.6 / 84.9) | 27.9 | 297 | 970 s |

- **Dense** grows 2.5 times from 1,000 to 8,000 while tokens grow 2.9 times. It is the cleanest column: each run had its own GPU.
- **Sparse** is the larger part at every length, 4 to 5 times the dense time. It grows with the number of ids looked up.
- **Batching** jumps from about 4 ms to about 28 ms between the 5,000 and 6,000 caps. I did not find the cause.
- The `prediction` and `total` timers in `results.json` include LoadGen queue wait (the Server scenario issues queries faster than they are served), so they are left out.

## 3. How far to trust the latency numbers

- Sparse time is not the reference's. Rows are read from a packed memory-mapped file (section 4), and the lookup is NumPy code, not the reference's in-RAM embedding table.
- Four runs shared the CPUs at a time (8k, 7k, 6k, 5k together, then 4k to 1k), with other users' jobs on the host. Sparse and batching carry that noise: the 6,000 row has a lower sparse mean than the 5,000 row.
- Another user had small jobs on GPUs 4 to 7 during the sweep, so dense times can be slightly high.
- The uncapped run used 4 GPUs and reported 276 ms dense per batch, against 50 ms here on one GPU. The two are not comparable; the multi-GPU path adds per-batch transfer between processes.
- Trends across history length are sound for dense. For sparse, read the direction, not the exact ratios.

## 4. Two things the sweep exposed

**Item ids are rounded to float32 before lookup.** `DLRMv3SyntheticStreamingDataset.load_item` builds one tensor from a list that mixes integer ids with float ratings, so every value becomes float32 and is then cast back to integer. Ids above 16.7 million lose their low bits (ids near 400 million become multiples of 32).

- 285 million of the 307 million lookups (93%) read a different row than the id stored in the dataset.
- The test touches 32.1 million distinct rows, not 98.1 million.
- One id rounds to 1,000,000,000, one past the last row; the reference clamps it to row 999,999,999.
- This is the reference behaviour and the published accuracy depends on it, so it is left unchanged. It means the model effectively uses about 1 in 32 to 1 in 64 rows of the upper part of the item table.

**The item rows had to be packed.** Mid-sweep, other users took about 400 GiB of RAM. The rows the test needs are spread over about 120 GiB of 4 KB pages in the 931 GiB table and no longer stayed cached, so the runs slowed to about 6 s per batch.

- `scripts/dlrm_v3/pack_item_rows.py` copies the 32.1 million rows into one 33 GB file; `--packed-item-rows` (env `PACKED_ITEM_ROWS`) makes the lookup read from it. Ids not in the file still come from the checkpoint.
- Values are identical: the 8,000 run reproduces the uncapped run to five digits.
- The file is at `/dev/shm/dlrm_v3_item_rows`, in RAM. Remove it when done: `rm -rf /dev/shm/dlrm_v3_item_rows`.

## 5. How to rerun the sweep

```bash
.venv/bin/python scripts/dlrm_v3/request_stats.py --output logs/dlrm_v3/request_stats.json \
  --item-ids-output logs/dlrm_v3/request_item_ids.npy \
  --history-lengths-output logs/dlrm_v3/request_history_lengths.npy     # 10 min
PYTHONPATH=. .venv/bin/python scripts/dlrm_v3/pack_item_rows.py --output /dev/shm/dlrm_v3_item_rows   # 10 min
PACKED_ITEM_ROWS=/dev/shm/dlrm_v3_item_rows scripts/dlrm_v3/seq_len_sweep_streaming_100b.sh 4,5,6,7  # 1 h
.venv/bin/python scripts/dlrm_v3/seq_len_sweep_summary.py --output logs/dlrm_v3/seq_len_sweep/summary.json
```

- A cap keeps the newest items (`datasets/synthetic_streaming.py` now truncates with `keep_last=True`). The uncapped run is unaffected, since no request reaches the 14,335-item limit.
- Per-run outputs: `logs/dlrm_v3/seq_len_sweep/uih_<N>/`; table data: `logs/dlrm_v3/seq_len_sweep/summary.json`.
