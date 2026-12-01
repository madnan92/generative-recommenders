# KuaiRand-27K: 4K history baselines and semi-local attention against the full 16K window

Section 11 of [INFERENCE_KUAIRAND_27K.md](INFERENCE_KUAIRAND_27K.md) shows a 4,096-token request costs about an eighth of the GPU time of a 16,384-token one. This document measures what that cut does to accuracy, for three ways of choosing the 4K items, and compares them with semi-local attention (SLA), which keeps all 16K tokens and restricts attention inside the model. Inference only: every config scores the same checkpoint (`ckpts/kuairand-27k-ultra-16k-bf16-newest/best`, trained on 16K inputs).

## Summary

| Config | Tokens | Dense (GPU) ms | `is_click` AUC | NE | HR@10 | HR@200 |
|---|---|---|---|---|---|---|
| `full_16k` | 16,384 | 275.9 | 0.6637 | 0.9454 | 0.148 | 0.463 |
| `sla_16k` | 16,384 | 107.3 | 0.6626 | 0.9787 | 0.148 | 0.462 |
| `recent_4k` | 4,096 | 37.9 | 0.6693 | 0.9405 | 0.146 | 0.467 |
| `recent2k_random2k` | 4,096 | 37.8 | 0.6695 | 0.9401 | 0.148 | 0.466 |
| `recent2k_oldest2k` | 4,096 | 36.9 | 0.6685 | 0.9410 | 0.148 | 0.465 |

HR columns use uniform negatives. On this checkpoint the 4K configs lose no accuracy and cut GPU time 7.3 times. The three 4K selections are indistinguishable. Default semi-local attention costs 2.8 times a 4K config, ranks the same, and is worse calibrated.

Data: the 1,488 eval users whose sequence fills the window (`data/KuaiRand-27K/eval_16k`), 14,880 scored candidates.

```
scripts/kuairand/baselines_4k_27k.sh all          # timing, accuracy, ranking
.venv/bin/python scripts/kuairand/seq_len_sweep.py summarize-baselines
```

Configs. The source window is always the newest 16,368 history items; the 10 candidates and 6 contextual tokens are unchanged. Selected items stay in time order.

| Name | History kept | Tokens |
|---|---|---|
| `full_16k` | all 16,368 | 16,384 |
| `recent_4k` | newest 4,080 | 4,096 |
| `recent2k_random2k` | newest 2,040 + 2,040 sampled without replacement from the other 14,328 | 4,096 |
| `recent2k_oldest2k` | newest 2,040 + oldest 2,040 of the window | 4,096 |
| `sla_16k` | all 16,368, semi-local attention mask | 16,384 |

`sla_16k` uses the repo's default SLA settings (`hstu_ultra_semi_local`: `max_attn_len` 256, `full_attn_size` 256), set on the 12 layers of the same checkpoint with `--semi-local-attention` (`--semi_local_attention` for `infer_kuairand_27k.py`). A history row attends to the 256 rows before it. The last 256 history rows and the 10 candidates attend to the whole history. The weights are the full-attention ones; the repo's own SLA stack (8 layers, no target tokens) cannot load this checkpoint.

## Inference time

Same setting as the sequence length sweep (section 11 of the inference doc): LoadGen Server, 40 users/s, 4,000 queries, batch 16, Triton kernels, one H100 and 24 pinned cores per config, 10 fresh-process runs. Mean ± standard deviation, ms:

| Config | LoadGen latency | Model time per batch of 16 | Dense (GPU) | Sparse (CPU) |
|---|---|---|---|---|
| `full_16k` | 561.5 ± 33.7 | 350.8 ± 31.9 | 275.9 ± 10.2 | 32.5 ± 3.6 |
| `recent_4k` | 254.6 ± 5.2 | 59.9 ± 4.6 | 37.9 ± 2.9 | 16.8 ± 0.4 |
| `recent2k_random2k` | 255.3 ± 4.5 | 60.5 ± 4.0 | 37.8 ± 2.3 | 17.6 ± 0.8 |
| `recent2k_oldest2k` | 251.6 ± 1.2 | 57.8 ± 1.2 | 36.9 ± 0.4 | 17.0 ± 0.4 |
| `sla_16k` | 352.4 ± 0.6 | 143.7 ± 0.5 | 107.3 ± 0.3 | 24.5 ± 0.3 |

`sla_16k` cuts dense time 2.6 times against `full_16k` and costs 2.8 times a 4K config. It still runs every per-token operation (layer norm, projections) on 16K tokens; only the attention shrinks. It ran alone on one GPU, the other four configs ran four at a time, which favours it slightly on the sparse column.

The three 4K configs cost the same. Against `full_16k`, dense time is 7.3 times lower and model time 5.9 times lower. LoadGen latency drops only 2.2 times because about 190 ms of it is the wait for a batch to fill.

## Accuracy, `is_click`

Difference to `full_16k` in parentheses. `recent2k_random2k` is the mean over 3 sampling seeds; the seed standard deviation is at most 0.0003 on every metric.

| Config | AUC | Normalized entropy | Accuracy | Logloss |
|---|---|---|---|---|
| `full_16k` | 0.6637 | 0.9454 | 0.6962 | 0.8460 |
| `recent_4k` | 0.6693 (+0.0055) | 0.9405 (-0.0049) | 0.7004 (+0.0042) | 0.8416 (-0.0044) |
| `recent2k_random2k` | 0.6695 (+0.0058) | 0.9401 (-0.0053) | 0.7003 (+0.0041) | 0.8412 (-0.0047) |
| `recent2k_oldest2k` | 0.6685 (+0.0047) | 0.9410 (-0.0044) | 0.6988 (+0.0026) | 0.8420 (-0.0040) |
| `sla_16k` | 0.6626 (-0.0011) | 0.9787 (+0.0333) | 0.7001 (+0.0038) | 0.8757 (+0.0298) |

All three 4K configs score slightly better than the full window on all four metrics. The three differ from each other by at most 0.001 AUC. `sla_16k` keeps the AUC of `full_16k` but its normalized entropy and logloss are 0.03 worse: the ordering of candidates holds and the predicted probabilities are off, as expected when a mask the model was not trained with changes the scale of the attention output. AUC of the other tasks:

| Task | `full_16k` | `recent_4k` | `recent2k_random2k` | `recent2k_oldest2k` | `sla_16k` |
|---|---|---|---|---|---|
| is_like | 0.8544 | 0.8634 | 0.8638 | 0.8630 | 0.8511 |
| is_follow | 0.7195 | 0.7367 | 0.7419 | 0.7408 | 0.7297 |
| is_comment | 0.7875 | 0.7975 | 0.7884 | 0.7844 | 0.7854 |
| is_forward | 0.5817 | 0.5929 | 0.5783 | 0.5490 | 0.5668 |
| long_view | 0.6646 | 0.6684 | 0.6684 | 0.6683 | 0.6642 |
| is_profile_enter | 0.7078 | 0.7174 | 0.7134 | 0.7119 | 0.7040 |

(`is_hate` is left out: too few positives in 14,880 rows for a stable AUC.)

## Ranking, HR@K and NDCG@K

The ranker scores only the 10 held-out items, so these use sampled negatives. Target: the user's last clicked item among the 10 held-out items. It is ranked by `is_click` score among 1,000 sampled videos the user never interacted with, the same 1,000 for every config. 268 of the 1,488 users have no click among their held-out items and are excluded, leaving 1,220. Mean ± standard error.

Uniform negatives (sampled uniformly over video ids):

| Config | HR@10 | NDCG@10 | HR@50 | NDCG@50 | HR@200 | NDCG@200 |
|---|---|---|---|---|---|---|
| `full_16k` | 0.148 ± 0.010 | 0.100 ± 0.008 | 0.254 ± 0.013 | 0.122 ± 0.008 | 0.463 ± 0.014 | 0.153 ± 0.007 |
| `recent_4k` | 0.146 ± 0.010 | 0.099 ± 0.008 | 0.253 ± 0.013 | 0.122 ± 0.008 | 0.467 ± 0.014 | 0.153 ± 0.007 |
| `recent2k_random2k` | 0.148 ± 0.010 | 0.099 ± 0.008 | 0.254 ± 0.013 | 0.122 ± 0.008 | 0.466 ± 0.014 | 0.153 ± 0.007 |
| `recent2k_oldest2k` | 0.148 ± 0.010 | 0.100 ± 0.008 | 0.255 ± 0.013 | 0.122 ± 0.008 | 0.465 ± 0.014 | 0.153 ± 0.007 |
| `sla_16k` | 0.148 ± 0.010 | 0.098 ± 0.007 | 0.259 ± 0.013 | 0.122 ± 0.007 | 0.462 ± 0.014 | 0.152 ± 0.007 |

Popularity negatives (sampled in proportion to interaction count over the train users):

| Config | HR@10 | NDCG@10 | HR@50 | NDCG@50 | HR@200 | NDCG@200 |
|---|---|---|---|---|---|---|
| `full_16k` | 0.041 ± 0.006 | 0.026 ± 0.004 | 0.098 ± 0.009 | 0.037 ± 0.004 | 0.224 ± 0.012 | 0.056 ± 0.004 |
| `recent_4k` | 0.041 ± 0.006 | 0.025 ± 0.004 | 0.095 ± 0.008 | 0.037 ± 0.004 | 0.224 ± 0.012 | 0.056 ± 0.004 |
| `recent2k_random2k` | 0.041 ± 0.006 | 0.025 ± 0.004 | 0.093 ± 0.008 | 0.036 ± 0.004 | 0.223 ± 0.012 | 0.055 ± 0.004 |
| `recent2k_oldest2k` | 0.041 ± 0.006 | 0.025 ± 0.004 | 0.094 ± 0.008 | 0.036 ± 0.004 | 0.227 ± 0.012 | 0.056 ± 0.004 |
| `sla_16k` | 0.040 ± 0.006 | 0.026 ± 0.004 | 0.088 ± 0.008 | 0.036 ± 0.004 | 0.223 ± 0.012 | 0.056 ± 0.004 |

Paired per-user differences to `full_16k` are at most 0.005 with a standard error of 0.002 to 0.006 (full table in `logs/kuairand/baselines_4k/summary.md`). The one exception is `sla_16k` HR@50 with popularity negatives, -0.011 ± 0.003, in a table that is otherwise at chance level. No config is separable from another on the uniform-negative metrics.

With popularity negatives the target's mean rank is 507 of 1,001 and HR@200 is 0.22 against 0.20 for a random ordering. The `is_click` score does not rank a user's clicked item above popular videos, so that table cannot show differences between configs. With uniform negatives the mean rank is 299.

## Reading the result

- On this checkpoint, cutting the input to 4K loses no accuracy on any of the 10 metrics and saves 7.3 times the GPU time.
- The choice of which 4K items to keep does not matter at the resolution of this test.
- Default SLA applied to this checkpoint is worse than any 4K config on both axes: 2.8 times the GPU time, the same ranking quality, and worse calibration. A checkpoint trained with the SLA mask would be the fair version of this comparison.
- This does not show that long histories carry no signal. The checkpoint saw one epoch of 20,464 users and does not appear to use the older 12K items; a model trained longer, or trained per baseline, could differ.

Limits:

1. Single checkpoint, 1 epoch, trained on 16K inputs. The 4K configs are a 16K model served with less context, not models trained for 4K.
2. The two mixed configs leave time gaps inside the history that the model never saw in training.
3. `sla_16k` applies the SLA mask to weights trained with full attention. It measures the mask's cost and how much this checkpoint tolerates it, not the accuracy of a model trained with SLA.
4. No confidence interval on the AUC, NE, accuracy and logloss differences: per-row predictions were not saved, so only the seed spread of `recent2k_random2k` is known.
5. HR and NDCG from sampled negatives are comparable across these four configs only, not with published numbers.
6. Timing ran with the four non-SLA configs concurrently on separate GPUs and cores; `sla_16k` ran alone. `full_16k` is 2% slower on dense time and noisier than in the sequence length sweep.

## Files

| File | Role |
|---|---|
| `scripts/kuairand/baselines_4k_27k.sh` | runs the timing, accuracy and ranking stages; `ONLY="sla_16k"` limits the configs |
| `scripts/kuairand/seq_len_sweep.py` | `subset` (eval_16k data), `negatives [--uniform]`, `summarize-baselines` |
| `generative_recommenders/dlrm_v3/datasets/utils.py` | `select_uih_indices`: the three history selections |
| `generative_recommenders/dlrm_v3/datasets/kuairand.py` | `uih_selection`, `uih_source_seq_len`, `uih_selection_seed` |
| `generative_recommenders/modules/hstu_ultra.py` | `set_semi_local_attention`: SLA mask on a loaded model |
| `generative_recommenders/dlrm_v3/inference/main.py` | `--max-seq-len`, `--uih-selection`, `--uih-selection-seed`, `--semi-local-attention` |
| `generative_recommenders/dlrm_v3/train/infer.py`, `infer_kuairand_27k.py` | `--all_rows`, `--max_seq_len`, `--uih_selection`, `--semi_local_attention`, `--rank_negatives` |
| `logs/kuairand/baselines_4k/` | per-run results, `summary.json`, `summary.md` (all paired differences) |
