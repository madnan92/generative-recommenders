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
- 307 million item lookups over 32.1 million distinct table rows, spread over the whole 1-billion-row table. The dataset holds 98.1 million distinct ids for these lookups; `SEQ_LEN_SWEEP_STREAMING_100B.md`, section 4, explains the difference.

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

Moved to `SEQ_LEN_SWEEP_STREAMING_100B.md`: accuracy and latency for history caps of 1,000 to 8,000 items, the float32 id rounding in the reference, and the packed item rows.

Short version: accuracy is flat from 3,000 items up, and a 3,000 cap halves the latency per batch.
