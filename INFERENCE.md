# Inference for trained research-stack HSTU checkpoints

`infer.py` loads a checkpoint written by `main.py`, scores it on the eval split, and reports retrieval metrics and latency. Attention runs through dense `torch.einsum` by default. `--attention_kernel` routes it through `HammerKernel` dispatch (`generative_recommenders/ops/hstu_attention.py:hstu_mha`) instead.

Runs below: 2026-11-23, one H100 80GB per job, torch 2.14.1+cu130.

## 1. Usage

Pass the gin config the checkpoint was trained with. Only the architecture and dataset settings are read from it.

```bash
# einsum (default)
CUDA_VISIBLE_DEVICES=0 python3 infer.py \
  --gin_config_file=configs/ml-1m/hstu-sampled-softmax-n128-final.gin \
  --ckpt_path='ckpts/ml-1m-l200/<checkpoint>'

# attention through HammerKernel
CUDA_VISIBLE_DEVICES=0 python3 infer.py \
  --gin_config_file=configs/ml-1m/hstu-sampled-softmax-n128-final.gin \
  --ckpt_path='ckpts/ml-1m-l200/<checkpoint>-norab-triton_...' \
  --attention_kernel=triton \
  --output=result.json
```

| Flag | Default | Meaning |
|---|---|---|
| `--gin_config_file` | required | Training config for the checkpoint. Use the `-large-` gin for `HSTU-b16-*` (ml-20m, amzn-books) or `HSTU-b8-*` (ml-1m) checkpoints. |
| `--ckpt_path` | required | File under `ckpts/<dataset>-l<N>/`. |
| `--attention_kernel` | `einsum` | `einsum`, `triton`, `hammer_pytorch`, or another `HammerKernel` name. |
| `--output` | empty | Optional path for the JSON result. The result is always logged to stdout. |

Kernel names:

| Value | Path |
|---|---|
| `einsum` (or `pytorch`) | Dense `torch.einsum` in `research/modeling/sequential/hstu.py`. Supports the relative attention bias. |
| `triton` | `HammerKernel.TRITON`, fused Triton kernel. |
| `hammer_pytorch` | `HammerKernel.PYTORCH`, the reference implementation in `ops/pytorch/pt_hstu_attention.py`. |

`pytorch` already meant the einsum path in existing configs and checkpoint names, so the `HammerKernel.PYTORCH` reference is spelled `hammer_pytorch`.

## 2. What it does

1. Reads the training settings from the parsed gin file (`train_fn.*` bindings, falling back to `train_fn` defaults).
2. Loads the checkpoint and strips the `module.` prefix left by `DistributedDataParallel`.
3. Detects whether the checkpoint has relative attention bias weights and builds the model to match, whichever gin variant was passed.
4. Builds the eval loader without shuffling. Single process, single GPU, no DDP.
5. Embeds all items once, then for each batch of 128 users encodes the history and retrieves top-k over every item (`eval_metrics_v2_from_tensors` in `research/data/eval.py`).
6. Reports every metric averaged over users, plus timing.

Output fields:

| Field | Meaning |
|---|---|
| `metrics` | `ndcg@{1,10,50,100,200}`, `hr@{1,10,50,100,200,500,1000}`, `mrr`, and the `>=4` rating variants. |
| `num_users`, `num_batches` | Size of the eval split. |
| `total_s`, `users_per_s` | Wall time of the eval loop, including data loading and the first batch. |
| `first_batch_ms` | First batch, which pays for CUDA warmup and Triton compilation. |
| `batch_ms_mean`, `batch_ms_p50`, `batch_ms_p99` | Per-batch model time with the first batch excluded. Covers encode plus top-k, not data loading. |

## 3. Constraints

1. `HammerKernel` attention has no relative attention bias and no KV cache. It only runs on checkpoints trained without the bias (names containing `-norab`). A bias-trained checkpoint with `--attention_kernel=triton` stops with an error that says so.
2. Head dimensions are zero-padded to a power of two before the kernel call, because the Triton kernel does not compile otherwise. Padding with zeros leaves the result unchanged.
3. The eval split is the one the trainer uses: each user's last item is the target.
4. Preprocessed data must exist under `tmp/`. See section 6.

## 4. Results

Every run reproduces the final-epoch NDCG@10 and HR@10 that training logged for the same checkpoint (`logs/timing/*.jsonl`) to within 0.0001.

### 4.1 Same weights, three kernels (no-bias checkpoints)

Batch = 128 users. p50 is per-batch encode plus top-k.

| Dataset / model | Users | NDCG@10 | HR@10 | einsum p50 | triton p50 | hammer_pytorch p50 | triton vs einsum |
|---|---|---|---|---|---|---|---|
| ml-1m hstu | 6040 | 0.1590 | 0.2821 | 5.6 ms | 6.1 ms | 6.2 ms | 0.9x |
| ml-20m hstu | 138493 | 0.1705 | 0.2987 | 9.2 ms | 7.1 ms | 9.2 ms | 1.3x |
| ml-20m hstu-large | 138493 | 0.1838 | 0.3195 | 28.5 ms | 10.8 ms | 32.0 ms | 2.6x |
| amzn-books hstu | 694897 | 0.0191 | 0.0355 | 8.6 ms | 7.2 ms | 8.4 ms | 1.2x |
| amzn-books hstu-large | 694897 | 0.0187 | 0.0351 | 12.6 ms | 10.9 ms | 14.3 ms | 1.16x |

The three kernels agree on every metric to within 0.0001 for each checkpoint.

Full timing for the same runs:

| Run | users/s | first batch | mean | p50 | p99 |
|---|---|---|---|---|---|
| ml-1m hstu, einsum | 3958 | 501 ms | not recorded here | 5.6 ms | 6.5 ms |
| ml-1m hstu, triton | 561 | 5398 ms | not recorded here | 6.1 ms | 4293 ms |
| ml-1m hstu, hammer_pytorch | 4080 | 423 ms | not recorded here | 6.2 ms | 6.8 ms |
| ml-20m hstu, einsum | 6032 | 490 ms | 9.4 ms | 9.2 ms | 11.3 ms |
| ml-20m hstu, triton | 5195 | 5305 ms | 11.4 ms | 7.1 ms | 11.3 ms |
| ml-20m hstu, hammer_pytorch | 5906 | 477 ms | 9.5 ms | 9.2 ms | 13.8 ms |
| ml-20m hstu-large, einsum | 3182 | 542 ms | 29.0 ms | 28.5 ms | 35.3 ms |
| ml-20m hstu-large, triton | 4762 | 5256 ms | 15.1 ms | 10.8 ms | 13.7 ms |
| ml-20m hstu-large, hammer_pytorch | 2939 | 545 ms | 32.1 ms | 32.0 ms | 34.3 ms |
| amzn-books hstu, einsum | 8732 | 460 ms | 8.6 ms | 8.6 ms | 12.2 ms |
| amzn-books hstu, triton | 9027 | 4844 ms | 8.1 ms | 7.2 ms | 9.9 ms |
| amzn-books hstu, hammer_pytorch | 8726 | 520 ms | 8.6 ms | 8.4 ms | 11.1 ms |
| amzn-books hstu-large, einsum | 6731 | 524 ms | 12.9 ms | 12.6 ms | 17.2 ms |
| amzn-books hstu-large, triton | 7139 | 4968 ms | 11.8 ms | 10.9 ms | 13.9 ms |
| amzn-books hstu-large, hammer_pytorch | 6177 | 510 ms | 14.5 ms | 14.3 ms | 19.3 ms |

Reading the timing:

- The batch time includes the top-k search over all items. That cost is the same for every kernel, so it narrows the gap where the encoder is cheap: amzn-books has 695k items and sequence length 50.
- Triton pays about 5 s on the first batch against about 0.5 s for the others. On ml-1m one later batch took 4.3 s, and on ml-20m the Triton mean sits well above its p50 (15.1 vs 10.8 ms large, 11.4 vs 7.1 ms base). Both point to more compilation after the first batch. The cause was not traced.
- Because of that, end-to-end throughput can be lower with Triton on short runs: ml-1m (561 vs 3958 users/s) and ml-20m hstu (5195 vs 6032).

### 4.2 Bias-trained checkpoints (einsum only)

| Dataset / model | NDCG@10 | HR@10 | HR@50 | HR@200 | users/s | p50 |
|---|---|---|---|---|---|---|
| ml-1m hstu | 0.1660 | 0.2932 | 0.5714 | 0.7689 | 4142 | 6.5 ms |
| ml-20m hstu | 0.1883 | 0.3263 | 0.5893 | 0.7953 | 5597 | 11.1 ms |
| ml-20m hstu-large | 0.2112 | 0.3574 | 0.6150 | 0.8069 | 2559 | 39.3 ms |
| amzn-books hstu | 0.0204 | 0.0381 | 0.0912 | 0.1659 | 8611 | 8.9 ms |
| amzn-books hstu-large | 0.0259 | 0.0469 | 0.1057 | 0.1870 | 5203 | 18.1 ms |

### 4.3 Cost of dropping the relative attention bias

| Dataset / model | NDCG@10 with bias | NDCG@10 no bias | Change | HR@10 with bias | HR@10 no bias |
|---|---|---|---|---|---|
| ml-1m hstu | 0.1660 | 0.1590 | -4% | 0.2932 | 0.2821 |
| ml-20m hstu | 0.1883 | 0.1705 | -9% | 0.3263 | 0.2987 |
| ml-20m hstu-large | 0.2112 | 0.1838 | -13% | 0.3574 | 0.3195 |
| amzn-books hstu | 0.0204 | 0.0191 | -6% | 0.0381 | 0.0355 |
| amzn-books hstu-large | 0.0259 | 0.0187 | -28% | 0.0469 | 0.0351 |

The `HammerKernel` path requires a no-bias model, and the no-bias models are less accurate on every dataset. The Triton speedup in 4.1 is measured on the weaker model. Against the bias-trained model on einsum, Triton on the no-bias model is 3.6x faster per batch on ml-20m hstu-large (39.3 vs 10.8 ms) at 13% lower NDCG@10.

### 4.4 Not run

- ml-3b checkpoints. `tmp/ml-3b` has not been regenerated.
- The ml-1m hstu-large (`HSTU-b8-*`) checkpoints.
- Multi-GPU inference. `infer.py` is single GPU.

## 5. Code changes

| File | Change |
|---|---|
| `infer.py` (new) | absl CLI mirroring `main.py`. |
| `generative_recommenders/research/trainer/infer.py` (new) | `infer_fn`: checkpoint load, model build, eval loop, metrics and timing. |
| `generative_recommenders/research/modeling/sequential/hstu.py` | `attention_kernel` resolves to any `HammerKernel` (`_resolve_hammer_kernel`, `_hstu_attention_hammer`). The einsum path now accepts models without the relative attention bias; it used to assert. |
| `generative_recommenders/research/trainer/train.py` | Model and negatives-sampler construction moved out of `train_fn` into `build_model` and `build_negatives_sampler`, shared with inference. Training behaviour is unchanged. |

Training regression check after the refactor: a 1-epoch ml-1m run of `main.py` exited 0 for both einsum and Triton.

## 6. Reproducing

```bash
# data: ml-1m, ml-20m, amzn-books into tmp/ (about 7 minutes, downloads about 1.1 GB)
mkdir -p tmp && python3 preprocess_public_data.py

# one run
CUDA_VISIBLE_DEVICES=0 python3 infer.py \
  --gin_config_file=configs/ml-20m/hstu-sampled-softmax-n128-large-final.gin \
  --ckpt_path='ckpts/ml-20m-l200/HSTU-b16-h8-dqk32-dv32-lsilud0.2-ad0.0-norab-triton_DotProduct_local-l2-eps1e-06_ssl-t0.05-n128-b128-lr0.001-wu0-wd0-2026-10-28_ep100' \
  --attention_kernel=triton --output=logs/infer/ml-20m_hstu-large_norab_triton.json
```

Artifacts from the ml-20m and amzn-books runs:

- `logs/infer/jobs.txt`: one line per run, `name|gin|checkpoint|kernel`.
- `logs/infer/<name>.json` and `.log`: result and full log for each of the 16 runs.
- `logs/infer/preprocess.log`: preprocessing output.

The ml-1m numbers came from an earlier ad hoc run and are not saved under `logs/infer/`.
