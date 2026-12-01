# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyre-unsafe

"""Inference for checkpoints written by dlrm_v3/train/train_ranker.py."""

import copy
import json
import logging
import math
import socket
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import gin
import numpy as np
import torch
from generative_recommenders.dlrm_v3.checkpoint import (
    load_nonsparse_checkpoint,
    load_sparse_checkpoint,
)
from generative_recommenders.dlrm_v3.datasets.dataset import (
    collate_fn,
    kjt_batch_func,
)
from generative_recommenders.dlrm_v3.train.utils import (
    cleanup,
    HammerToTorchDataset,
    make_model,
    make_optimizer_and_shard,
    make_train_test_dataloaders,
    setup,
)
from generative_recommenders.dlrm_v3.utils import get_dataset, MetricsLogger
from generative_recommenders.modules.dlrm_hstu import DlrmHSTUConfig
from generative_recommenders.modules.hstu_ultra import set_semi_local_attention
from torch.utils.data import DataLoader, Subset

logger: logging.Logger = logging.getLogger(__name__)

HSTU_ULTRA_STACK = "hstu_ultra"
# Reported name -> name logged by MetricsLogger. AUC is window-only in torchrec;
# the eval window covers the whole eval split.
_REPORTED_METRICS: Dict[str, str] = {
    "auc": "window_auc",
    "gauc": "lifetime_gauc",
    "ne": "lifetime_ne",
    "logloss": "lifetime_logloss",
    "accuracy": "lifetime_accuracy",
}
RANK_CUTOFFS: Tuple[int, ...] = (10, 50, 200)
CLICK_ACTION_WEIGHT = 1  # is_click bit in action_weights


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def _percentile(sorted_values: List[float], q: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def _metrics_by_task(
    metrics: Dict[str, Any], task_names: List[str]
) -> Dict[str, Dict[str, float]]:
    return {
        task: {
            name: float(metrics[f"metric/{logged_name}/{task}"])
            for name, logged_name in _REPORTED_METRICS.items()
        }
        for task in task_names
    }


def _load_model(
    ckpt_path: str,
    hstu_ultra: bool,
    device: torch.device,
    semi_local_attention: bool = False,
) -> Tuple[torch.nn.Module, DlrmHSTUConfig, Dict[str, Any]]:
    # torchrec's sharding planner needs a process group, even for one rank.
    setup(rank=0, world_size=1, master_port=_free_port(), device=device)
    model, model_configs, embedding_table_configs = make_model(
        hstu_ultra_stack_name=HSTU_ULTRA_STACK if hstu_ultra else None,
    )
    model, _ = make_optimizer_and_shard(model=model, device=device, world_size=1)
    load_sparse_checkpoint(model=model, path=ckpt_path)
    load_nonsparse_checkpoint(model=model, device=device, path=ckpt_path)
    model.eval()
    if semi_local_attention:
        num_layers = set_semi_local_attention(model)
        assert num_layers > 0, "no STU layers found"
        logger.info(f"semi-local attention on {num_layers} layers")
    return model, model_configs, embedding_table_configs


def _make_dataset(
    dataset: str,
    dataset_path_prefix: str,
    model_configs: DlrmHSTUConfig,
    embedding_table_configs: Dict[str, Any],
    max_seq_len: Optional[int],
    uih_selection: str,
    uih_selection_seed: int,
) -> Any:
    """Builds the dataset over every row of the file, without a train/test split.

    The model keeps its trained window; `max_seq_len` shortens the requests and
    `uih_selection` picks which history items survive.
    """
    dataset_configs = model_configs
    if max_seq_len is not None:
        assert max_seq_len <= model_configs.max_seq_len
        dataset_configs = copy.copy(model_configs)
        dataset_configs.max_seq_len = max_seq_len
    dataset_class, kwargs = get_dataset(
        name=dataset, new_path_prefix=dataset_path_prefix
    )
    return dataset_class(
        hstu_config=dataset_configs,
        embedding_config=embedding_table_configs,
        is_inference=False,
        uih_selection=uih_selection,
        uih_source_seq_len=model_configs.max_seq_len,
        uih_selection_seed=uih_selection_seed,
        **kwargs,
    )


def _write_result(result: Dict[str, Any], output_path: str) -> None:
    logger.info(json.dumps(result, indent=2))
    if output_path:
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)


def infer_fn(
    ckpt_path: str,
    dataset_path_prefix: str = "",
    hstu_ultra: bool = True,
    num_batches: Optional[int] = None,
    output_path: str = "",
    dataset: str = "kuairand-27k",
    all_rows: bool = False,
    max_seq_len: Optional[int] = None,
    uih_selection: str = "recent",
    uih_selection_seed: int = 0,
    batch_size: int = 16,
    semi_local_attention: bool = False,
) -> Dict[str, Any]:
    """Scores a trained checkpoint on the held-out users and reports metrics and latency.

    The training gin config must already be parsed. By default the eval split
    is the one the trainer uses (the users after `train_split_percentage`),
    read in file order and without dropping the last partial batch. With
    `all_rows` every row of the dataset file is scored, and `max_seq_len`,
    `uih_selection` and `uih_selection_seed` shorten the requests. Single
    process, single GPU.
    """
    device = torch.device("cuda:0")
    model, model_configs, embedding_table_configs = _load_model(
        ckpt_path, hstu_ultra, device, semi_local_attention
    )
    if all_rows:
        ds = _make_dataset(
            dataset,
            dataset_path_prefix,
            model_configs,
            embedding_table_configs,
            max_seq_len,
            uih_selection,
            uih_selection_seed,
        )
        dataloader = DataLoader(
            dataset=Subset(HammerToTorchDataset(dataset=ds), range(ds.get_item_count())),
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
            num_workers=2,
            prefetch_factor=4,
            pin_memory=True,
        )
    else:
        assert max_seq_len is None and uih_selection == "recent", (
            "max_seq_len and uih_selection need all_rows"
        )
        if dataset_path_prefix:
            gin.bind_parameter(
                "make_train_test_dataloaders.new_path_prefix", dataset_path_prefix
            )
        _, split_dataloader = make_train_test_dataloaders(
            hstu_config=model_configs,
            embedding_table_configs=embedding_table_configs,
        )
        dataloader = DataLoader(
            dataset=split_dataloader.dataset,
            batch_size=split_dataloader.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
            num_workers=split_dataloader.num_workers,
            prefetch_factor=split_dataloader.prefetch_factor,
            pin_memory=True,
        )
    metric_logger = MetricsLogger(
        multitask_configs=model_configs.multitask_configs,
        batch_size=dataloader.batch_size,
        window_size=1000,
        device=device,
        rank=0,
        tensorboard_log_path="",
    )

    def _tick() -> float:
        torch.cuda.synchronize(device)
        return time.perf_counter()

    batch_seconds: List[float] = []
    num_users = 0
    num_candidates = 0
    num_uih_items = 0
    with torch.no_grad():
        run_start = _tick()
        for batch_idx, sample in enumerate(dataloader):
            if num_batches is not None and batch_idx >= num_batches:
                break
            sample.to(device)
            batch_start = _tick()
            _, _, _, preds, labels, weights = model.forward(
                sample.uih_features_kjt,
                sample.candidates_features_kjt,
            )
            batch_seconds.append(_tick() - batch_start)
            candidates_per_user = sample.candidates_features_kjt.lengths().view(
                len(sample.candidates_features_kjt.keys()), -1
            )[0]
            metric_logger.update(
                mode="eval",
                predictions=preds,
                labels=labels,
                weights=weights,
                num_candidates=candidates_per_user,
            )
            num_users += candidates_per_user.numel()
            num_candidates += int(candidates_per_user.sum())
            num_uih_items += int(
                sample.uih_features_kjt[
                    model_configs.uih_post_id_feature_name
                ].lengths().sum()
            )
        total_seconds = _tick() - run_start

    # The first batch pays for CUDA warmup and Triton compilation.
    steady = sorted(batch_seconds[1:] or batch_seconds)
    result = {
        "ckpt_path": ckpt_path,
        "hstu_ultra": hstu_ultra,
        "max_seq_len": max_seq_len or model_configs.max_seq_len,
        "uih_selection": uih_selection,
        "uih_selection_seed": uih_selection_seed,
        "semi_local_attention": semi_local_attention,
        "num_users": num_users,
        "num_candidates": num_candidates,
        "mean_uih_items": num_uih_items / max(num_users, 1),
        "num_batches": len(batch_seconds),
        "total_s": total_seconds,
        "users_per_s": num_users / total_seconds,
        "first_batch_ms": batch_seconds[0] * 1e3,
        "batch_ms_mean": statistics.mean(steady) * 1e3,
        "batch_ms_p50": _percentile(steady, 0.50) * 1e3,
        "batch_ms_p99": _percentile(steady, 0.99) * 1e3,
        "metrics": _metrics_by_task(
            metric_logger.compute(mode="eval"), metric_logger.task_names
        ),
    }
    _write_result(result, output_path)
    cleanup()
    return result


def rank_fn(
    ckpt_path: str,
    negatives_path: str,
    dataset_path_prefix: str = "",
    hstu_ultra: bool = True,
    num_batches: Optional[int] = None,
    output_path: str = "",
    dataset: str = "kuairand-27k",
    max_seq_len: Optional[int] = None,
    uih_selection: str = "recent",
    uih_selection_seed: int = 0,
    batch_size: int = 16,
    semi_local_attention: bool = False,
    task_index: int = 0,
) -> Dict[str, Any]:
    """Ranks one held-out clicked item per user against sampled negatives.

    The target is the last clicked item among the user's held-out candidates;
    users without one are skipped. `negatives_path` is an int64 .npy array of
    shape (rows in the dataset file, negatives per user) of video ids. Each
    forward pass scores as many candidates per user as the model was trained
    with, so the candidates are spread over several passes that share one
    history. The score is the prediction of task `task_index` (is_click).
    Reports HR@K and NDCG@K for K in RANK_CUTOFFS.
    """
    device = torch.device("cuda:0")
    model, model_configs, embedding_table_configs = _load_model(
        ckpt_path, hstu_ultra, device, semi_local_attention
    )
    ds = _make_dataset(
        dataset,
        dataset_path_prefix,
        model_configs,
        embedding_table_configs,
        max_seq_len,
        uih_selection,
        uih_selection_seed,
    )
    per_pass = model_configs.max_num_candidates
    negatives = np.load(negatives_path)
    num_rows = ds.get_item_count()
    assert negatives.shape[0] == num_rows, "one row of negatives per dataset row"
    assert negatives.shape[1] % per_pass == 0, f"negatives must fill {per_pass}-wide passes"
    video_table_size = embedding_table_configs["video_id"].num_embeddings
    negatives = negatives % video_table_size

    def _scores(uih_kjt: Any, candidate_kjts: List[Any]) -> torch.Tensor:
        _, _, _, preds, _, _ = model.forward(
            uih_kjt, kjt_batch_func(candidate_kjts).to(device)
        )
        return preds[task_index].float().view(len(candidate_kjts), per_pass).cpu()

    ranks: List[float] = []
    skipped = 0
    start = time.perf_counter()
    with torch.no_grad():
        for batch_idx, first_row in enumerate(range(0, num_rows, batch_size)):
            if num_batches is not None and batch_idx >= num_batches:
                break
            rows, uih_kjts, held_out, query_times = [], [], [], []
            for row in range(first_row, min(first_row + batch_size, num_rows)):
                data = ds.seq_logs_frame.iloc[row]
                uih, candidates = ds.load_uih(data, per_pass)
                clicked = [
                    i
                    for i, weight in enumerate(candidates[1])
                    if weight & CLICK_ACTION_WEIGHT
                ]
                if len(candidates[0]) < per_pass or not clicked:
                    skipped += 1
                    continue
                rows.append((row, clicked[-1]))
                uih_kjts.append(ds.build_uih_kjt(data, uih))
                held_out.append(candidates)
                query_times.append(max(uih[2]))
            if not rows:
                continue
            uih_kjt = kjt_batch_func(uih_kjts).to(device)
            # First pass: the real held-out candidates, which holds the target.
            target_scores = _scores(
                uih_kjt,
                [
                    ds.build_candidates_kjt(*candidates, query_time=query_time)
                    for candidates, query_time in zip(held_out, query_times)
                ],
            )
            target_scores = torch.stack(
                [target_scores[i, slot] for i, (_, slot) in enumerate(rows)]
            )
            negative_scores = []
            zeros = [0] * per_pass
            for offset in range(0, negatives.shape[1], per_pass):
                negative_scores.append(
                    _scores(
                        uih_kjt,
                        [
                            ds.build_candidates_kjt(
                                negatives[row, offset : offset + per_pass].tolist(),
                                zeros,
                                zeros,
                                query_time=query_time,
                            )
                            for (row, _), query_time in zip(rows, query_times)
                        ],
                    )
                )
            negative_scores = torch.cat(negative_scores, dim=1)
            above = (negative_scores > target_scores[:, None]).sum(dim=1)
            tied = (negative_scores == target_scores[:, None]).sum(dim=1)
            ranks.extend((1 + above + tied / 2).tolist())
            logger.info(
                f"rank batch {batch_idx}: {len(ranks)} users, "
                f"{time.perf_counter() - start:.0f}s"
            )

    def _mean_and_stderr(values: List[float]) -> Dict[str, float]:
        return {
            "mean": statistics.mean(values),
            "stderr": statistics.stdev(values) / math.sqrt(len(values))
            if len(values) > 1
            else 0.0,
        }

    metrics: Dict[str, Dict[str, float]] = {}
    for k in RANK_CUTOFFS:
        metrics[f"hr@{k}"] = _mean_and_stderr([float(r <= k) for r in ranks])
        metrics[f"ndcg@{k}"] = _mean_and_stderr(
            [1.0 / math.log2(r + 1) if r <= k else 0.0 for r in ranks]
        )
    result = {
        "ckpt_path": ckpt_path,
        "max_seq_len": max_seq_len or model_configs.max_seq_len,
        "uih_selection": uih_selection,
        "uih_selection_seed": uih_selection_seed,
        "semi_local_attention": semi_local_attention,
        "num_users": len(ranks),
        "num_users_without_click": skipped,
        "num_candidates": 1 + int(negatives.shape[1]),
        "mean_rank": statistics.mean(ranks),
        "total_s": time.perf_counter() - start,
        "metrics": metrics,
        "ranks": ranks,
    }
    _write_result(result, output_path)
    cleanup()
    return result
