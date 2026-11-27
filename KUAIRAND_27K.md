# HSTU Ultra on KuaiRand-27K: changes, scripts and results

Branch `hstu_v2`, base commit `975180c`. Run date 2026-11-26, one H100 80GB, torch 2.14.1+cu130. Commits: `4986b64` (kernel fix) and the one after it (KuaiRand-27K).

Model: HSTU Ultra, 12 layers, 4 heads x 128, embedding 512, full causal self-attention, 16,384-item window, BF16 autocast, batch 16.

## 1. Run it

```bash
# 1. Preprocess (about 12 minutes, about 80 GB host RAM)
scripts/kuairand/preprocess_27k.sh

# 2. Train on GPU 0 (about 1 hour 57 minutes for 5 epochs)
scripts/kuairand/train_27k.sh 0
```

| Script | What it does |
|---|---|
| `scripts/kuairand/preprocess_27k.sh` | Writes `data/KuaiRand-27K/data/processed_seqs.csv` (12.8 GB, 27,285 rows). Downloads the archive only if the four standard logs are missing. |
| `scripts/kuairand/train_27k.sh [gpu] [run_name]` | Trains, evaluates after every epoch, keeps the best checkpoint, then prints the per-epoch eval lines and `best.json`. |

`train_27k.sh` settings:

| Setting | Default | How to change |
|---|---|---|
| GPU | 0 | first argument |
| Run name | `kuairand-27k-ultra-16k-bf16` | second argument |
| Checkpoint metric | `auc` | `CHECKPOINT_METRIC=accuracy\|auc\|ne\|logloss` |
| Checkpoint task | `is_click` | `CHECKPOINT_TASK=<task>`, or `CHECKPOINT_TASK=` for the mean over all tasks |
| Epochs | 5 | `train_loop.num_epochs` in `generative_recommenders/dlrm_v3/train/gin/kuairand_27k.gin` |

Outputs for a run named `<run>`:

| Path | Content |
|---|---|
| `ckpts/<run>/best/` | Best checkpoint, about 31 GB |
| `ckpts/<run>/best.json` | Epoch, step and eval metrics of that checkpoint |
| `logs/kuairand/<run>.log` | Full training log |
| `logs/kuairand/<run>.jsonl` | One row per epoch: phase timing and eval metrics |

The command the script runs:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m generative_recommenders.dlrm_v3.train.train_ranker \
  --dataset kuairand-27k --mode train --hstu-ultra \
  --dataset-path-prefix "$PWD" \
  --checkpoint-path "$PWD/ckpts/kuairand-27k-ultra-16k-bf16" \
  --checkpoint-metric auc --checkpoint-task is_click \
  --timing-output logs/kuairand/kuairand-27k-ultra-16k-bf16.jsonl
```

Resources measured on this host:

| Resource | Value |
|---|---|
| GPU memory, peak | 54 GiB |
| Host RAM, peak | 81 GiB |
| Dataset load before step 1 | 326 s |
| Training | 0.9 s/step, 1,279 steps and about 20 minutes per epoch |
| Eval | 3.5 to 4 minutes per epoch |
| Checkpoint save | 75 s |
| Free disk needed | about 60 GB while a new best replaces the old one |

## 2. Results

Eval on the 6,821 held-out users (25% split), after each epoch. Logloss is in bits (log base 2), as torchrec reports it.

| Epoch | is_click AUC | is_click NE | is_click logloss | is_click accuracy | long_view AUC | long_view NE | Checkpoint |
|---|---|---|---|---|---|---|---|
| 0 | 0.701 | 0.918 | 0.911 | 0.651 | 0.704 | 0.914 | saved |
| 1 | 0.640 | 1.281 | 1.272 | 0.610 | 0.634 | 1.318 | kept |
| 2 | 0.625 | 1.707 | 1.695 | 0.599 | 0.618 | 1.866 | kept |
| 3 | 0.598 | 2.616 | 2.597 | 0.586 | 0.612 | 2.853 | kept |
| 4 | 0.586 | 3.242 | 3.219 | 0.575 | 0.596 | 3.118 | kept |

- The best model is epoch 0. It is stored in `ckpts/kuairand-27k-ultra-16k-bf16/best`.
- The model overfits from epoch 1 on. AUC falls every epoch and NE passes 1, which means the predictions are worse calibrated than predicting the base rate.
- KuaiRand-1K with the same model shows the same pattern: best at epoch 0 with is_click AUC 0.699 and NE 1.039, then worse.

Logs for this run: `logs/kuairand/train_27k_ultra16k.log` and `logs/kuairand/train_27k_ultra16k.jsonl`. It was started by hand with the command above, before `train_27k.sh` existed. The script was dry-run to check its command line and has not yet been used for a full training run.

## 3. Changes

### 3.1 Triton attention fix

File: `generative_recommenders/ops/triton/triton_hstu_attention.py`.

- **Symptom:** training went NaN (27K at step 131, 1K Ultra at step 2).
- **Cause:** on Hopper GPUs the kernel uses tensor descriptors (TMA). The fused training path passes q, k, v and their gradients as views into a wider buffer, and the descriptors assumed a dense row stride. The forward result was wrong and parts of dk and dv were never written.
- **Fix:** 12 descriptors (6 in the backward kernel, 6 in the forward wrappers) now use the real row stride.
- **Checked:** the Triton kernel matches the PyTorch reference to 0.2 to 0.4% for dense and view inputs with TMA on and off. Per-layer gradients of the full model match the PyTorch-kernel run. `ops/tests/hstu_ultra_test` (8) and `modules/tests/test_hstu_ultra` (5) pass.
- **Not checked:** `ops/tests/hstu_attention_tma_test` did not finish in 25 minutes with or without the fix. `ops/tests/hstu_compute_test` has 1 failure and 1 error that are identical without the fix.
- **Consequence:** every DLRM-v3 result produced on this host before the fix used wrong attention and is discarded. The research-stack results in `INFERENCE.md` are unaffected.

### 3.2 KuaiRand-27K dataset

| File | Change |
|---|---|
| `dlrm_v3/preprocess_public_data.py` | 27K logs interleave in time across files, so all four are concatenated and sorted by `user_id, time_ms`. The 1K path is unchanged. The download is skipped when the logs exist. |
| `dlrm_v3/utils.py` | `kuairand-27k` registered in `SUPPORTED_DATASETS` and `get_dataset`. |
| `dlrm_v3/train/train_ranker.py`, `train/gin/kuairand_27k.gin` | `--dataset kuairand-27k` for training. |
| `dlrm_v3/inference/main.py`, `inference/gin/kuairand_27k.gin` | `kuairand-27k` for inference. Not run: `mlperf_loadgen` is not installed here. |

Paths above are under `generative_recommenders/`. Dataset statistics are in `data/KuaiRand-27K/DATASET_STATS.md`.

### 3.3 Embedding tables without ID collisions

File: `generative_recommenders/dlrm_v3/configs.py`. 27K tables are sized to the real ID counts, so no two IDs share a row.

| Table | Rows, KuaiRand-27K |
|---|---|
| `video_id` | 32,038,725 |
| `user_id` | 27,285 |
| `user_active_degree` | 10 |
| `follow_user_num_range` | 9 |
| `fans_user_num_range` | 10 |
| `friend_user_num_range` | 8 |
| `register_days_range` | 9 |

Total 30.6 GiB at FP16. KuaiRand-1K keeps its previous sizes.

### 3.4 Sequence length

File: `generative_recommenders/dlrm_v3/configs.py`. `HSTU_ULTRA_KUAIRAND_MAX_SEQ_LEN = 16384` applies to KuaiRand when `--hstu-ultra` is set. Other datasets keep 1,536. Ten slots hold the candidates, so the history is at most 16,374 items. 22.2% of 27K users are longer and are truncated.

### 3.5 Eval after every epoch, best checkpoint, new metrics

| File | Change |
|---|---|
| `dlrm_v3/train/utils.py` | `train_loop` evaluates on the held-out split after each epoch and saves a checkpoint only when the chosen metric improves. The timing row gains eval and checkpoint time and the eval metrics. Metric logging now happens every `metric_log_frequency` steps; the condition was inverted. |
| `dlrm_v3/checkpoint.py` | `save_best_dmp_checkpoint` writes to `best.tmp`, swaps it into `best`, then writes `best.json`. |
| `dlrm_v3/train/train_ranker.py` | `--checkpoint-frequency best`, `--checkpoint-metric`, `--checkpoint-task`. |
| `dlrm_v3/utils.py` | `MetricsLogger` adds logloss (through NE) and AUC to the existing NE, accuracy and GAUC. |
| `train/gin/kuairand_1k.gin`, `kuairand_27k.gin` | `eval_every_epoch`, `checkpoint_on_best_eval`, `checkpoint_metric = "accuracy"`. |

The gin default metric is mean accuracy over the eight tasks. Use a single-task metric instead, as `train_27k.sh` does:

- Mean accuracy is dominated by rare tasks, where predicting "no" is already about 99% accurate.
- Mean NE is unusable. `is_forward` reaches about 3.8e8 on eval and swamps the mean.

## 4. Open items

1. Overfitting after one epoch. Not investigated. Candidates: lower learning rate, dropout, or more than one sample per user.
2. `dlrm_v3/inference/main.py` on 27K needs `mlperf_loadgen`.
3. `hstu_attention_tma_test` runtime and the two `hstu_compute_test` problems, both present before the fix.
