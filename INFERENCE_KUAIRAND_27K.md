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
