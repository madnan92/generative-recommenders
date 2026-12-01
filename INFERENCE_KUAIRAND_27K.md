# Inference for HSTU Ultra checkpoints on KuaiRand-27K

`infer_kuairand_27k.py` loads a checkpoint written by `generative_recommenders/dlrm_v3/train/train_ranker.py`, scores the held-out users, and reports per-task metrics and latency. Training is described in `KUAIRAND_27K.md`.

Run date 2026-11-27, one H100 80GB, torch 2.14.1+cu130. Model: HSTU Ultra, 12 layers, full causal self-attention, 16,384-item window, BF16. Checkpoint: `ckpts/kuairand-27k-ultra-16k-bf16/best` (epoch 0, step 1,279).

## 1. Usage

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python infer_kuairand_27k.py \
  --ckpt_path=ckpts/kuairand-27k-ultra-16k-bf16/best \
  --output=logs/kuairand/infer_27k.json
```

| Flag | Default | Meaning |
|---|---|---|
| `--ckpt_path` | required | Checkpoint directory holding `sparse/` and `non_sparse.ckpt`. |
| `--output` | empty | Optional path for the JSON result. The result is always logged to stdout. |
| `--num_batches` | all | Stop after this many batches. |
| `--hstu_ultra` | true | Pass `--nohstu_ultra` for a checkpoint trained without `--hstu-ultra`. |
| `--gin_config_file` | `generative_recommenders/dlrm_v3/train/gin/kuairand_27k.gin` | Config the checkpoint was trained with. |
| `--dataset_path_prefix` | repo root | Directory that contains `data/KuaiRand-27K`. |

Needs `data/KuaiRand-27K/data/processed_seqs.csv` (`scripts/kuairand/preprocess_27k.sh`), one 80 GB GPU and about 80 GB of host RAM.

## 2. What it does

1. Parses the training gin config and builds the same model the trainer builds.
2. Shards the embedding tables onto one GPU and loads the sparse and dense parts of the checkpoint. Optimizer and metric state are not loaded.
3. Takes the trainer's eval split: the last 25% of users in file order, 6,821 users.
4. Scores every user once, in file order, in batches of 16. Each user contributes 10 candidates, the last 10 items of the sequence. The last partial batch is kept.
5. Reports AUC, GAUC, NE, logloss and accuracy per task, plus timing.

Output fields:

| Field | Meaning |
|---|---|
| `metrics.<task>` | `auc`, `gauc`, `ne`, `logloss` (bits, log base 2), `accuracy` over the whole split. |
| `num_users`, `num_candidates`, `num_batches` | Size of the scored split. |
| `total_s`, `users_per_s` | Wall time of the scoring loop, including data loading and the first batch. |
| `first_batch_ms` | First batch, which pays for CUDA warmup and Triton compilation. |
| `batch_ms_mean`, `batch_ms_p50`, `batch_ms_p99` | Model forward time per batch, first batch excluded. |

## 3. Results

6,821 users, 68,210 candidates, 427 batches.

| Task | AUC | GAUC | NE | Logloss (bits) | Accuracy |
|---|---|---|---|---|---|
| is_click | 0.701 | 0.555 | 0.918 | 0.911 | 0.651 |
| long_view | 0.703 | 0.573 | 0.914 | 0.838 | 0.696 |
| is_like | 0.881 | 0.579 | 0.738 | 0.120 | 0.975 |
| is_follow | 0.756 | 0.539 | 0.933 | 0.023 | 0.998 |
| is_comment | 0.740 | 0.523 | 0.948 | 0.032 | 0.997 |
| is_profile_enter | 0.699 | 0.550 | 0.954 | 0.167 | 0.974 |
| is_hate | 0.641 | 0.635 | 1.060 | 0.004 | 1.000 |
| is_forward | 0.607 | 0.519 | 1.024 | 0.016 | 0.999 |

Reading the metrics:

- **Agreement with training:** is_click AUC is 0.7009 here and 0.7010 in the trainer's epoch 0 eval. The trainer drops the last partial batch and scores 6,816 users; this script scores all 6,821.
- **NE:** below 1 means better than predicting the task's base rate. Six tasks are below 1. `is_hate` and `is_forward`, the two rarest labels (0.05% and 0.09% positive), are above 1.
- **Accuracy on rare tasks** is close to the share of negatives and says little about the model.
- **GAUC** is the per-user AUC over that user's 10 candidates, so it is lower and noisier than AUC over all candidates.

Timing:

| Measure | Value |
|---|---|
| Dataset load before scoring | about 5.5 minutes |
| Scoring loop | 124 s, 55 users/s |
| First batch | 26.3 s |
| Per batch, p50 | 143 ms |
| Per batch, p99 | 204 ms |
| Per batch, mean | 218 ms |

The mean is above the p99 because a few batches after the first were much slower than the rest. The cause was not traced.

## 4. Limits

1. One process, one GPU.
2. Attention runs through the Triton kernel the model was trained with. There is no kernel switch like `infer.py --attention_kernel`.
3. The model is built in training mode (`is_inference=False`) so the forward pass returns labels for the metrics. The serving path is `dlrm_v3/inference/main.py`, covered in section 6.
4. Only the KuaiRand-27K checkpoint above was tested. `--nohstu_ultra` and other gin files were not run.

## 5. Files

| File | Content |
|---|---|
| `infer_kuairand_27k.py` | absl entry point, same shape as `infer.py`. |
| `generative_recommenders/dlrm_v3/train/infer.py` | `infer_fn`: checkpoint load, eval split, scoring loop, metrics and timing. |
| `logs/kuairand/infer_27k.json`, `logs/kuairand/infer_27k.log` | Result and full log of the run above. |

## 6. MLPerf path: `dlrm_v3/inference/main.py`

The same checkpoint runs through the MLPerf LoadGen benchmark. Run date 2026-11-27, `WORLD_SIZE=1`, batch 16.

Setup, once:

```bash
cd generative_recommenders/dlrm_v3/inference/thirdparty/loadgen
CFLAGS="-std=c++14 -O3" uv pip install --python ../../../../../.venv/bin/python .
git checkout -- .   # the build rewrites two generated files
```

Wrapper script, which runs the commands below and prints the result:

```bash
scripts/kuairand/infer_27k.sh eval   # accuracy mode, then accuracy.py
scripts/kuairand/infer_27k.sh perf   # performance mode, TARGET_QPS=60 by default
```

Arguments are `[mode] [gpu] [checkpoint]`. `TARGET_QPS`, `BATCH_SIZE`, `OUT` and `PYTHON` override the defaults. Results go to `logs/kuairand/mlperf_27k_<mode>/`.

The underlying commands. LoadGen writes its logs to the working directory, so they run from a results directory:

```bash
REPO=/disk1/madnan/generative-recommenders
CKPT=$REPO/ckpts/kuairand-27k-ultra-16k-bf16/best

# accuracy mode: scores the 6,821 held-out users once
mkdir -p $REPO/logs/kuairand/mlperf_27k_eval && cd $REPO/logs/kuairand/mlperf_27k_eval
WORLD_SIZE=1 CUDA_VISIBLE_DEVICES=0 $REPO/.venv/bin/python \
  -m generative_recommenders.dlrm_v3.inference.main \
  --dataset kuairand-27k --hstu-ultra --compute-eval \
  --model-path $CKPT --dataset-path-prefix $REPO --results-path results.json
$REPO/.venv/bin/python -m generative_recommenders.dlrm_v3.inference.accuracy \
  --path mlperf_log_accuracy.json --dataset kuairand-27k --results-path accuracy.json

# performance mode: Server scenario, 10,000 queries over all users
mkdir -p $REPO/logs/kuairand/mlperf_27k_perf && cd $REPO/logs/kuairand/mlperf_27k_perf
WORLD_SIZE=1 CUDA_VISIBLE_DEVICES=0 $REPO/.venv/bin/python \
  -m generative_recommenders.dlrm_v3.inference.main \
  --dataset kuairand-27k --hstu-ultra --target-qps 60 \
  --model-path $CKPT --dataset-path-prefix $REPO --results-path results.json
```

Accuracy, `is_click`, compared across the three paths:

| Path | Users | AUC | NE | Logloss (bits) | Accuracy |
|---|---|---|---|---|---|
| `main.py --compute-eval` + `accuracy.py` | 6,821 | 0.7009 | 0.9180 | 0.9114 | 0.6508 |
| `infer_kuairand_27k.py` | 6,821 | 0.7009 | 0.9180 | 0.9114 | 0.6508 |
| Trainer eval, epoch 0 | 6,816 | 0.7010 | 0.9179 | 0.9113 | 0.6509 |

`main.py` logs the predictions of the first task only, so `accuracy.py` reports `is_click` alone.

Performance, Server scenario at a 60 QPS target (one query is one user):

| Measure | Value |
|---|---|
| Completed | 60.5 users/s, 10,000 queries in 165 s |
| LoadGen latency, p50 / p99 | 318 ms / 556 ms |
| Model time per batch of 16, p50 / p99 | 180 ms / 272 ms |
| of which dense (GPU), p50 | 128 ms |
| of which sparse (CPU embedding lookup), p50 | 40 ms |
| Peak GPU memory | 2.2 GiB |
| LoadGen verdict | INVALID |

The verdict is INVALID because `user.conf` sets an 80 ms Server latency target and one batch at a 16K window takes about 180 ms. No higher QPS target was tried, so 60 users/s is not a measured peak.

Changes that made this path work:

| File | Change |
|---|---|
| `generative_recommenders/dlrm_v3/configs.py` | KuaiRand inference scores 10 candidates per user, as training does. It was 5. Applies to KuaiRand-1K too. |
| `generative_recommenders/dlrm_v3/inference/accuracy.py` | Takes `--dataset` and `--results-path`; AUC covers the whole log. It was hardcoded to the streaming dataset. |

`main.py` needed no change. The embedding tables sit on the CPU in this path, so GPU memory is small and the tables are held in host RAM.

## 7. History length of the eval users

Items per user before the 10 scored candidates, counted from `processed_seqs.csv` for the 6,821 eval users (80,733,519 interactions). The model sees at most 16,368 history items: the 16,384 window minus 10 candidates and 6 contextual features.

| Percentile | Full history | What the model sees |
|---|---|---|
| min | 90 | 90 |
| p1 | 594 | 594 |
| p5 | 1,396 | 1,396 |
| p10 | 2,192 | 2,192 |
| p20 | 3,751 | 3,751 |
| p25 | 4,522 | 4,522 |
| p30 | 5,294 | 5,294 |
| p40 | 6,871 | 6,871 |
| p50 | 8,647 | 8,647 |
| p60 | 10,690 | 10,690 |
| p70 | 13,512 | 13,512 |
| p75 | 15,067 | 15,067 |
| p80 | 17,225 | 16,368 |
| p90 | 24,550 | 16,368 |
| p95 | 32,983 | 16,368 |
| p99 | 56,370 | 16,368 |
| p99.9 | 107,655 | 16,368 |
| max | 227,990 | 16,368 |
| mean | 11,826 | 9,211 |

1,488 users (21.8%) have more than 16,368 history items and are truncated.

Truncation now keeps the newest items. Each sequence is stored in ascending time order, and `DLRMv3KuaiRandDataset` calls `maybe_truncate_seq(..., keep_last=True)`, so a truncated user is scored from the 16,368 items just before the candidates. Training and both inference paths use the same code.

Before this change the oldest 16,368 items were kept (`y[:max_seq_len]`) while the candidates were still the last 10, so the items in between were dropped. Among the first 300 users in the file, 61 are truncated; for those the median drop was 10,080 items and the median time gap between the last kept item and the first candidate was 11.3 days (maximum 25.5 days). MovieLens and the streaming dataset still keep the oldest items.

The results in sections 3 and 6 come from the checkpoint trained with keep-oldest truncation and were measured before the change. Scoring that checkpoint now feeds it keep-newest inputs, which it was not trained on.

## 8. Keep-oldest against keep-newest truncation

One epoch each (1,279 steps), same config, scored on the same 6,821 held-out users with `infer_kuairand_27k.py`. Run date 2026-11-27.

| Setting | Checkpoint | Result file |
|---|---|---|
| Keep oldest | `ckpts/kuairand-27k-ultra-16k-bf16/best` | `logs/kuairand/infer_27k.json` |
| Keep newest | `ckpts/kuairand-27k-ultra-16k-bf16-newest/best` | `logs/kuairand/infer_27k_newest.json` |

The keep-newest run:

```bash
NUM_EPOCHS=1 scripts/kuairand/train_27k.sh 0 kuairand-27k-ultra-16k-bf16-newest
```

| Task | AUC, oldest | AUC, newest | NE, oldest | NE, newest | Logloss, oldest | Logloss, newest |
|---|---|---|---|---|---|---|
| is_click | 0.7009 | 0.7034 | 0.9180 | 0.9115 | 0.9114 | 0.9049 |
| long_view | 0.7034 | 0.7044 | 0.9138 | 0.9110 | 0.8382 | 0.8356 |
| is_profile_enter | 0.6988 | 0.7184 | 0.9542 | 0.9467 | 0.1672 | 0.1659 |
| is_forward | 0.6072 | 0.6092 | 1.0235 | 1.0091 | 0.0164 | 0.0162 |
| is_like | 0.8808 | 0.8814 | 0.7384 | 0.7491 | 0.1204 | 0.1221 |
| is_comment | 0.7403 | 0.7437 | 0.9485 | 0.9622 | 0.0317 | 0.0321 |
| is_follow | 0.7555 | 0.7379 | 0.9329 | 0.9590 | 0.0227 | 0.0234 |
| is_hate | 0.6413 | 0.6101 | 1.0601 | 1.1329 | 0.0035 | 0.0038 |

- **Better on AUC and NE:** `is_click`, `long_view`, `is_profile_enter`, `is_forward`.
- **Mixed:** `is_like` and `is_comment` gain a little AUC and lose NE.
- **Worse:** `is_follow` and `is_hate`, both rare labels.
- **Accuracy** is unchanged to three decimals on every task.

This is one run per setting. Run-to-run variation was not measured, so the 0.0025 AUC gain on `is_click` may be within noise. Only the 21.8% of users with truncated histories see different inputs.

## 9. Batch layout: no padding

Short histories are not padded, either to 16,384 or to the longest user in the batch. Each batch is one flat tensor holding the real tokens of its 16 users end to end, with a `seq_offsets` vector of 17 entries marking the user boundaries. A user's length is history plus 6 contextual tokens plus 10 candidates, so a user at the cap is exactly 16,384.

Measured at the first attention layer for the first five eval batches, keep-newest checkpoint, `HammerKernel.TRITON`, `bfloat16`. Padding to 16,384 would give 262,144 rows.

| Batch | Layer input | Shortest user | Longest user | Users at the cap | Rows against padded |
|---|---|---|---|---|---|
| 0 | (144,579, 512) | 2,311 | 16,384 | 5 | 55% |
| 1 | (184,099, 512) | 1,462 | 16,384 | 6 | 70% |
| 2 | (136,748, 512) | 837 | 16,384 | 3 | 52% |
| 3 | (152,800, 512) | 1,786 | 16,384 | 4 | 58% |
| 4 | (159,242, 512) | 673 | 16,384 | 3 | 61% |

`max_seq_len` is passed to the kernels as 16,384. It bounds the launch grid and is not a padding target. The pure-PyTorch fallback kernel (`HammerKernel.PYTORCH`) does pad to the batch maximum; neither inference path uses it.

## 10. Tensor shapes inside one HSTU Ultra layer

Recorded by hooking each call inside the layer for the same five batches. `L` is the number of rows in the batch (the sum of the 16 user lengths). All 12 layers of a batch have identical shapes, and only `L` changes between batches. Everything is `bfloat16` unless noted.

| Step | Operation | Input | Output |
|---|---|---|---|
| 1 | Input layer norm | `x` (L, 512) | `normed_x` (L, 512); `mean`, `rstd` (L,) float32 |
| 2 | Projection `addmm` | `normed_x` (L, 512), weight (512, 2048), bias (2048,) | `uvqk` (L, 2048) |
| 3 | Split `uvqk` into four views | `uvqk` (L, 2048) | `u`, `v`, `q`, `k`, each (L, 512) |
| 4 | Reshape per head | `q`, `k`, `v` (L, 512) | `q`, `k`, `v` (L, 4, 128) |
| 5 | SiLU on `u` | `u` (L, 512) | `u` (L, 512) |
| 6 | Sort users by length | lengths (16,) | `sort_by_length_indices` (16,) int64 |
| 7 | Causal attention | `q`, `k`, `v` (L, 4, 128), `seq_offsets` (17,), `num_targets` (16,) | `attn` (L, 4, 128), viewed as (L, 512) |
| 8 | Output layer norm and concat | `attn` (L, 512), `u` (L, 512) | `y` (L, 1536); `mean`, `rstd` (L,) float32 |
| 9 | Output `addmm` with residual | `y` (L, 1536), weight (1536, 512), `x` (L, 512) | layer output (L, 512) |

Notes on the steps:

- **Step 3:** `q`, `k` and `v` are column slices of `uvqk`, so they are non-contiguous views with a row stride of 2,048 elements. The attention kernel reads them in place through tensor descriptors (`enable_tma=True`). This is the layout the stride fix in commit `4986b64` addresses.
- **Step 7:** `num_targets` is 10 for every user, `max_attn_len` is 0 (full causal) and `contextual_seq_len` is 0. The attention score matrix is never stored. Scores are computed block by block inside the kernel, per user and per head, over that user's own length.
- **Step 8:** `y` concatenates three (L, 512) blocks, `u`, `attn`, and `u` times the normed `attn`. Dropout is 0 and `training` is false.
- **Step 9:** computes `x + y @ W`, so the output has the input's shape and feeds the next layer.

Sizes per batch. The two widest tensors are `uvqk` and `y`. Query-key pairs are counted as the causal triangle of each user, per head; padded to 16,384 that would be 2.15 billion.

| Batch | L | `uvqk` (L, 2048) | `y` (L, 1536) | Query-key pairs per head | Pairs against padded |
|---|---|---|---|---|---|
| 0 | 144,579 | 565 MiB | 424 MiB | 0.93 billion | 43% |
| 1 | 184,099 | 719 MiB | 539 MiB | 1.25 billion | 58% |
| 2 | 136,748 | 534 MiB | 401 MiB | 0.81 billion | 38% |
| 3 | 152,800 | 597 MiB | 448 MiB | 0.92 billion | 43% |
| 4 | 159,242 | 622 MiB | 467 MiB | 1.05 billion | 49% |

- **Linear steps scale with L:** steps 1, 2, 8 and 9 cost 52% to 70% of the padded size.
- **Attention scales with the sum of squared lengths:** 38% to 58% of the padded cost, lower than the row share because short users cost quadratically less.
- **Not measured:** time per step and the kernel's autotuned block sizes.

## 11. Inference time against sequence length

A sweep of the request length through `dlrm_v3/inference/main.py`, to show what a long history costs at serving time. Run date 2026-11-27.

Setup:

- **Users:** the 1,488 eval users whose sequence fills the 16,384 window (`data/KuaiRand-27K/data/eval_users_16k.csv`), so every request is exactly the swept length. The newest items are kept.
- **Model:** the keep-newest checkpoint with its 16,384 window. `--max-seq-len` shortens the requests only.
- **Load:** LoadGen Server scenario, fixed 40 users/s target, 4,000 queries per run, batch 16. Each run completed 39.3 to 39.4 users/s.
- **Runs:** 10 per length, each a fresh process. One H100 and 24 pinned cores per length, six lengths running at the same time.

```bash
scripts/kuairand/seq_len_sweep.py subset      # once: writes data/KuaiRand-27K/eval_16k
scripts/kuairand/sweep_seq_len_27k.sh         # 60 runs, about 70 minutes on 6 GPUs
scripts/kuairand/seq_len_sweep.py summarize   # table, summary.json and the plot
```

Mean ± standard deviation over the 10 runs of each run's mean, in ms:

| Sequence length | LoadGen latency | Model time per batch of 16 | Dense (GPU) | Sparse (CPU embedding lookup) |
|---|---|---|---|---|
| 1,024 | 215.0 ± 0.6 | 22.7 ± 0.5 | 16.6 ± 0.4 | 5.9 ± 0.5 |
| 2,048 | 218.0 ± 1.2 | 25.3 ± 0.8 | 18.9 ± 1.2 | 6.2 ± 0.6 |
| 4,096 | 248.4 ± 0.3 | 54.7 ± 0.4 | 34.4 ± 0.2 | 16.9 ± 0.3 |
| 8,192 | 312.0 ± 2.4 | 116.2 ± 2.2 | 88.6 ± 0.9 | 21.5 ± 0.6 |
| 12,288 | 402.9 ± 1.9 | 195.3 ± 1.7 | 162.6 ± 1.9 | 21.6 ± 0.3 |
| 16,384 | 532.0 ± 7.9 | 323.1 ± 8.0 | 269.9 ± 3.5 | 28.4 ± 1.4 |

![Dense (GPU) time per batch against sequence length](docs/kuairand_27k_seq_len_dense_time.png)

Reading the numbers:

- **Dense time** goes from 16.6 ms to 269.9 ms, 16 times, for 16 times the length. The growth is not even: 1.1 times from 1,024 to 2,048, 2.6 times from 4,096 to 8,192, and 3.0 times from 8,192 to 16,384. Attention work grows with the square of the length and takes over at long sequences.
- **Model time** is dense plus sparse plus about 0.2 ms to 25 ms of other per-batch work. At 16,384 one GPU can serve at most about 50 users/s (16 users every 323 ms); at 1,024 it is about 700 users/s.
- **Sparse time** is the embedding lookup on the CPU, where this benchmark keeps the tables. It grows with the number of tokens, from 5.9 ms to 28.4 ms. The copy of the embeddings to the GPU is counted in dense time.
- **LoadGen latency** includes the wait for a batch of 16 to fill. At 40 users/s that wait averages about 190 ms per query and is the same at every length, so latency is roughly 190 ms plus model time.

Limits:

1. The 40 users/s target was chosen to stay under the capacity at 16,384. A different target changes the LoadGen latency column and leaves the other three unchanged.
2. The six lengths ran concurrently on separate GPUs and separate cores but share memory bandwidth, which can affect the sparse column.
3. Accuracy at the shorter lengths was not measured here. Section 12 measures it at 4,096.

## 12. Cutting the history to 4K, and semi-local attention

Moved to [BASELINES_4K_KUAIRAND_27K.md](BASELINES_4K_KUAIRAND_27K.md): three ways of keeping 4K history items and the default semi-local attention mask, each against the full 16K window on inference time, AUC, normalized entropy, accuracy, logloss, HR@K and NDCG@K.
