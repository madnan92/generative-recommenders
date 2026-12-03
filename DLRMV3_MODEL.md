# How DLRMv3 works (MLPerf `sampled-streaming-100b` configuration)

DLRMv3 is a sequential recommender. It reads one user's interaction history as a token sequence, runs it through a transformer (HSTU), and outputs, for each candidate item, the probability that the user will like it.

This describes the model as implemented in this repo: `generative_recommenders/modules/dlrm_hstu.py` (model), `generative_recommenders/dlrm_v3/configs.py` (configuration), `generative_recommenders/dlrm_v3/inference/` (benchmark).

## 1. Input

One request is one user at one point in time.

| Input | Size in the benchmark | Content |
|---|---|---|
| User id | 1 token | contextual feature |
| History (UIH) | 4,630 to 8,758 items, up to 14,335 | per item: item id, category id, the rating the user gave (1 to 5), a timestamp |
| Candidates | 2,048 items | per item: item id, category id, query time |

The candidates' own ratings are in the request too, but only as labels. They are never model input.

Sequence budget: `max_seq_len` 16,384 = 1 user token + up to 14,335 history items + 2,048 candidates.

## 2. Output

One number per candidate: the probability that the user rates it 3.5 or higher (task `rating`, binary classification). That is 2,048 probabilities per request.

Accuracy mode compares them with the true labels and reports normalized entropy (NE), accuracy and AUC.

## 3. Forward pass, in order

### 3.1 Embedding lookup (sparse part, CPU)

Three tables, 512 wide, float16:

| Table | Rows | Used for |
|---|---|---|
| `item_id` | 1,000,000,000 | history items and candidates (shared) |
| `item_category_id` | 128 | history items and candidates (shared) |
| `user_id` | 10,000,000 | the user token |

The item table is 931 GiB. It is the reason the checkpoint is 1 TB.

### 3.2 One sequence per user

History and candidates are concatenated: `[user token, history items in time order, 2,048 candidates]`. Batches are jagged: flat tensors of shape `(sum of lengths, 512)` plus offsets. There is no padding.

### 3.3 Preprocessor (`ContextualPreprocessor`)

Each token is the sum of two parts:

- **Content embedding:** the item embedding through an MLP to 512, plus the category embedding through a second MLP.
- **Action embedding:** the rating is mapped to a bitmask (weights 1, 2, 4, 8, 16) and embedded, so the model knows how the user reacted to each history item. Candidates get a shared placeholder here, because their reaction is what is being predicted.

### 3.4 Positional encoder (`HSTUPositionalEncoder`)

Adds two learned embeddings to each token:

- **Position:** the distance of the item from the end of the history, 8,192 buckets. Items more than 8,191 positions back share the last bucket. All candidates get position 0.
- **Time:** the square root of the gap between the query time and the item's timestamp (in minutes), 2,048 buckets. In this synthetic dataset the timestamps are dummy constants, so this term carries no information here.

### 3.5 HSTU stack (dense part, GPU)

5 layers, 4 heads, 128 dimensions per head, model width 512. Each layer:

1. Layer norm, then one linear projection to four tensors `u`, `v`, `q`, `k`.
2. Attention weights are `SiLU(q·k)` scaled by 1/N. There is no softmax, so the weights do not have to sum to 1 and the intensity of a user's activity is preserved.
3. The attention output is the weighted sum of `v`.
4. A linear layer over `[u, attn, u × norm(attn)]`, added to the layer input as a residual.

### 3.6 Target-aware causal mask

- A history item attends only to earlier items.
- A candidate attends to the whole history and to itself, not to other candidates.

All 2,048 candidates are therefore scored in one pass, and each gets the result it would get if scored alone.

### 3.7 Candidate-side tower

Separately from the transformer, each candidate's raw item and category embeddings (2 x 512) go through an MLP (1,024 → 512 → 512, layer norm) to an item embedding.

### 3.8 Prediction head

For each candidate:

1. Take the transformer output at the candidate's position: the user as seen from that candidate.
2. Multiply it element-wise with the candidate's item embedding.
3. An MLP (512 → 512 → 1) and a sigmoid give the probability.

## 4. Training and evaluation data

- Synthetic streaming dataset: 5 million users, 1 billion items, 100 timestamps, 2 TB. The benchmark uses a 1% sample: 50,000 users, 28 GB.
- The model is trained on timestamps 0 to 89 and evaluated on timestamps 90 to 99.
- A user's history at timestamp `t` is everything they did before `t`, so histories grow with time (mean 6,677 items at timestamp 94, 7,035 at timestamp 99).
- The accuracy test scores 34,994 requests (the README says 34,996): the first 0.1% of about 3.5 million requests in each of the 10 inference timestamps.

Request statistics of the accuracy test (`logs/dlrm_v3/request_stats.json`, from `scripts/dlrm_v3/request_stats.py`):

| | min | p10 | p50 | mean | p90 | p99 | max |
|---|---|---|---|---|---|---|---|
| History items | 4,630 | 6,043 | 6,719 | 6,717 | 7,386 | 7,921 | 8,758 |
| Candidates | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 | 2,048 |
| Tokens per request | 6,679 | 8,092 | 8,768 | 8,766 | 9,435 | 9,970 | 10,807 |

No request is truncated. 42.6% of candidates have a positive label. The 34,994 requests make 307 million item lookups over 32.1 million distinct table rows (item ids are rounded to float32 before lookup; see `SEQ_LEN_SWEEP_STREAMING_100B.md`, section 4).

## 5. How the candidates are chosen

There is no retrieval stage. The dataset is synthetic, and `generative_recommenders/dlrm_v3/streaming_synthetic_data.py` draws each request's candidates from the same random process that generates the user's interactions.

For an inference request (timestamps 90 to 99), per user and timestamp `t`:

1. **User taste is fixed up front.** Each user gets 4 of the 128 categories at random.
2. **A category is drawn for each of 2,048 slots.** The probability of each of the user's 4 categories is `(alpha/4 + past count in that category) / (alpha + total past count)`, with `alpha` random in 1 to 500. Categories the user interacted with more are drawn more often.
3. **An item is drawn inside that category, uniformly** from the part of the category released so far: the first `(t+1)/100` of its 7.8 million items. Later timestamps see new items.
4. **Each candidate gets a rating,** the average of two parts:
   - a category part that depends on where the category sits in the user's list of 4 (about 4.5 for the first down to 2 for the last) and shifts with a cosine of `t`;
   - a fixed per-item quality from 1 to 5, drawn once for all 1 billion items.
5. **The label is `rating >= 3.5`.**

How candidates relate to history:

- At inference, those 2,048 items are the candidates. A random subset of them (Gaussian length, at least 33) becomes that timestamp's addition to the user's history for later timestamps.
- In training (timestamps 0 to 89) it is the reverse: the timestamp's interactions are generated first, and 32 of them are sampled at random as candidates.

What this means for the model:

- A candidate is always from one of the user's 4 categories, so the task is ranking within the user's interests, not finding them.
- To predict the label, the model has to learn which categories this user rates high (from the ratings in the history), each item's own quality (from the item embedding), and the time drift.
- Candidates are sampled with replacement and independently of the history, so a candidate can repeat an item the user has already seen.

## 6. Why the benchmark is shaped this way

- **Sparse and dense are split.** Embedding lookup is memory-bound and runs on CPU; the transformer is compute-bound and runs on GPU. `inference/main.py` times the two separately.
- **Each request is expensive.** About 8,800 tokens with full attention across the history, against a few hundred features per request in the older DLRMv2.
- **Reference accuracy:** NE 86.687%, accuracy 69.651%, AUC 78.663%. A submission must be within 99% of each. This repo reproduces them: see `MLPERF_DLRMV3_REPRO.md`.

## 7. Checked against the published checkpoint

- `non_sparse.ckpt` loads with no missing or unexpected keys: 5 layers, width 512, position table 8,192 x 512, time table 2,049 x 512.
- `max_seq_len` 16,384 is a config value. No checkpoint tensor stores it.
- Accuracy run: NE 86.688%, accuracy 69.650%, AUC 78.663%. Details in `MLPERF_DLRMV3_REPRO.md`.
