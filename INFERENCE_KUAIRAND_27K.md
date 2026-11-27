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
