# MLPerf DLRMv3 reference accuracy, reproduced (`sampled-streaming-100b`)

Result: all three metrics match the reference to within 0.001 percentage points. The run scored 34,994 requests, 2 fewer than the 34,996 in the README.

Run on 2026-12-01, 4 x H100 80GB (GPUs 0 to 3), torch 2.14.1+cu130, branch `hstu_v2`. Procedure from `generative_recommenders/dlrm_v3/inference/README.md`.

## 1. Accuracy

| Metric | Reference | Measured | Pass band (within 99%) | Result |
|---|---|---|---|---|
| NE | 86.687% | 86.688% | 85.820% to 87.554% | pass |
| Accuracy | 69.651% | 69.650% | at least 68.954% | pass |
| AUC | 78.663% | 78.663% | at least 77.876% | pass |

- Source: `logs/dlrm_v3/streaming_100b_accuracy/accuracy.json`, keys `lifetime_ne`, `lifetime_accuracy`, `lifetime_gauc` for task `rating`.
- The reference AUC is the per-request AUC averaged over requests (`lifetime_gauc`). It matches to five digits.
- LoadGen reported no warnings and no errors.

## 2. Request count: 34,994, not 34,996

The sampler scores `int(requests_in_timestamp * 0.001)` requests for each of timestamps 90 to 99 (`StreamingQuerySampler.get_num_unique_requests`, `dataset_percentage` 0.001 from `inference/gin/streaming_100b.gin`).

| Timestamp | 90 | 91 | 92 | 93 | 94 | 95 | 96 | 97 | 98 | 99 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Requests in dataset | 3,499,863 | 3,498,709 | 3,501,263 | 3,500,129 | 3,500,072 | 3,499,958 | 3,499,896 | 3,500,240 | 3,500,604 | 3,498,933 | 34,999,667 |
| Scored | 3,499 | 3,498 | 3,501 | 3,500 | 3,500 | 3,499 | 3,499 | 3,500 | 3,500 | 3,498 | 34,994 |

- The downloaded dataset passed md5, and the count is fixed by the dataset and the gin file, so the run cannot produce 34,996.
- Rounding does not explain the gap: rounding to nearest gives 35,000, rounding up gives 35,004.
- The README figure was probably written against a slightly different dataset sample or code revision. The metrics agree, so the 2 requests do not matter for the comparison.

## 3. Max sequence length

**16,384 tokens per request.**

- It is a config value, `max_seq_len` in `DlrmHSTUConfig` (`modules/dlrm_hstu.py`). No tensor in the checkpoint stores it.
- Budget: 1 user token + up to 14,335 history items + 2,048 candidates.
- What the checkpoint does fix (`non_sparse.ckpt`, loaded with no missing or unexpected keys):

| Tensor | Shape | Meaning |
|---|---|---|
| HSTU layers | 5 | 4 heads x 128, width 512, 16.7M dense parameters |
| Position table | 8,192 x 512 | index = distance from the end of the history; items further back share the last row |
| Time table | 2,049 x 512 | unused signal here, timestamps are dummy constants |
| `item_id` | 1,000,000,000 x 512, float16 | 931 GiB |
| `user_id` | 10,000,000 x 512, float16 | |
| `item_category_id` | 128 x 512, float16 | |

The position table distinguishes the most recent 8,191 history items. The longest history in the test is 8,758, so position clamping affects only the oldest items of the longest requests.

## 4. Request and history details

34,994 requests, one user each (`logs/dlrm_v3/request_stats.json`, from `scripts/dlrm_v3/request_stats.py`).

| | min | p10 | p50 | mean | p90 | p99 | max |
|---|---|---|---|---|---|---|---|
| History items | 4,630 | 6,043 | 6,719 | 6,717 | 7,386 | 7,921 | 8,758 |
| Candidates | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 |
| Tokens per request | 6,679 | 8,092 | 8,768 | 8,766 | 9,435 | 9,970 | 10,807 |

- No request reaches the 14,335-item limit, so nothing is truncated. The longest request uses 66% of the 16,384 budget.
- Histories grow with time: mean 6,409 items at timestamp 90, 7,035 at timestamp 99.
- Each history item carries an item id, a category id, a rating (1 to 5) and a timestamp.
- 42.6% of candidates have a positive label (rating at least 3.5).
- 307 million item lookups over 32.1 million distinct table rows, spread over the whole 1-billion-row table. The dataset holds 98.1 million distinct ids for these lookups; section 8.4 explains the difference.

## 5. How to rerun

```bash
scripts/dlrm_v3/download_streaming_100b.sh all        # dataset 29 GB, checkpoint 964 GB
.venv/bin/python scripts/dlrm_v3/request_stats.py --output logs/dlrm_v3/request_stats.json
scripts/dlrm_v3/accuracy_streaming_100b.sh 0,1,2,3    # 1 h 42 min on 4 H100
```

- Dataset lands in `data/streaming-100b/sampled_data/`, checkpoint in `ckpts/dlrm-v3-streaming-100b/`. All 16 files passed md5.
- Outputs: `logs/dlrm_v3/streaming_100b_accuracy/` (`run.log`, `results.json`, `mlperf_log_accuracy.json`, `accuracy.json`).

## 6. Deviation from the reference: memory-mapped item table

The reference loads the 931 GiB item table into RAM. This host had about 505 GiB free, so the run used `--mmap-sparse`:

- `item_id` rows are read from the 8 checkpoint shard files through `np.memmap` (`inference/mmap_sparse.py`, `MmapEmbedding`). The table is never built in memory.
- `user_id` and `item_category_id` load into RAM as in the reference.
- Weights and model code are unchanged. Without the flag, the reference loading path runs as before.
- Checked before the run: `MmapEmbedding` equals `torch.nn.functional.embedding` on a synthetic checkpoint, and a real `user_id` chunk read through the map equals `torch.load` of the same chunk.

## 7. Limits

- Latency is not comparable with the reference. Sparse lookup took 1.45 s per batch of 10 on average (p99 9.5 s) because rows come from disk; dense took 0.276 s per batch.
- Only the accuracy test was run. Performance mode (Server QPS) was not.
- This fork has local changes in `inference/main.py` and `accuracy.py` for KuaiRand. The matching metrics show the streaming path is not affected.

## 8. History length sweep

Same accuracy test, with each request capped to its newest N history items. All 2,048 candidates are always kept, so tokens per request = 1 + history + 2,048.

Result: accuracy is flat from 3,000 items up. Cutting the history from about 6,700 items to 3,000 halves the latency per batch and changes no metric by more than 0.003 percentage points.

### 8.1 Accuracy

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
- The 8,000 row equals the uncapped run of section 1 in all three metrics.
- Only the 1,000 cap shows a loss: AUC -0.036 points, NE +0.062 points.
- This fits how the data is generated (see `DLRMV3_MODEL.md`, section 5): a label depends on which of the user's 4 categories the candidate is in and on the item's own quality. A few thousand recent ratings are enough to learn the user's 4 category preferences; older items add nothing.

### 8.2 Latency per batch of 10 requests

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

### 8.3 How far to trust the latency numbers

- Sparse time is not the reference's. Rows are read from a packed memory-mapped file (section 8.4), and the lookup is NumPy code, not the reference's in-RAM embedding table.
- Four runs shared the CPUs at a time (8k, 7k, 6k, 5k together, then 4k to 1k), with other users' jobs on the host. Sparse and batching carry that noise: the 6,000 row has a lower sparse mean than the 5,000 row.
- Another user had small jobs on GPUs 4 to 7 during the sweep, so dense times can be slightly high.
- The uncapped run of section 1 used 4 GPUs and reported 276 ms dense per batch, against 50 ms here on one GPU. The two are not comparable; the multi-GPU path adds per-batch transfer between processes.
- Trends across history length are sound for dense. For sparse, read the direction, not the exact ratios.

### 8.4 Two things the sweep exposed

**Item ids are rounded to float32 before lookup.** `DLRMv3SyntheticStreamingDataset.load_item` builds one tensor from a list that mixes integer ids with float ratings, so every value becomes float32 and is then cast back to integer. Ids above 16.7 million lose their low bits (ids near 400 million become multiples of 32).

- 285 million of the 307 million lookups (93%) read a different row than the id stored in the dataset.
- The test touches 32.1 million distinct rows, not 98.1 million.
- One id rounds to 1,000,000,000, one past the last row; the reference clamps it to row 999,999,999.
- This is the reference behaviour and the published accuracy depends on it, so it is left unchanged. It means the model effectively uses about 1 in 32 to 1 in 64 rows of the upper part of the item table.

**The item rows had to be packed.** Mid-sweep, other users took about 400 GiB of RAM. The rows the test needs are spread over about 120 GiB of 4 KB pages in the 931 GiB table and no longer stayed cached, so the runs slowed to about 6 s per batch.

- `scripts/dlrm_v3/pack_item_rows.py` copies the 32.1 million rows into one 33 GB file; `--packed-item-rows` (env `PACKED_ITEM_ROWS`) makes the lookup read from it. Ids not in the file still come from the checkpoint.
- Values are identical: the 8,000 run reproduces section 1 to five digits.
- The file is at `/dev/shm/dlrm_v3_item_rows`, in RAM. Remove it when done: `rm -rf /dev/shm/dlrm_v3_item_rows`.

### 8.5 How to rerun the sweep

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
