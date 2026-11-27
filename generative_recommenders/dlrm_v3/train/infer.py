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

import json
import logging
import socket
import statistics
import time
from typing import Any, Dict, List, Optional

import gin
import torch
from generative_recommenders.dlrm_v3.checkpoint import (
    load_nonsparse_checkpoint,
    load_sparse_checkpoint,
)
from generative_recommenders.dlrm_v3.datasets.dataset import collate_fn
from generative_recommenders.dlrm_v3.train.utils import (
    cleanup,
    make_model,
    make_optimizer_and_shard,
    make_train_test_dataloaders,
    setup,
)
from generative_recommenders.dlrm_v3.utils import MetricsLogger
from torch.utils.data import DataLoader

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


def infer_fn(
    ckpt_path: str,
    dataset_path_prefix: str = "",
    hstu_ultra: bool = True,
    num_batches: Optional[int] = None,
    output_path: str = "",
) -> Dict[str, Any]:
    """Scores a trained checkpoint on the held-out users and reports metrics and latency.

    The training gin config must already be parsed. The eval split is the one
    the trainer uses (the users after `train_split_percentage`), read in file
    order and without dropping the last partial batch. Single process, single
    GPU.
    """
    device = torch.device("cuda:0")
    # torchrec's sharding planner needs a process group, even for one rank.
    setup(rank=0, world_size=1, master_port=_free_port(), device=device)
    if dataset_path_prefix:
        gin.bind_parameter(
            "make_train_test_dataloaders.new_path_prefix", dataset_path_prefix
        )

    model, model_configs, embedding_table_configs = make_model(
        hstu_ultra_stack_name=HSTU_ULTRA_STACK if hstu_ultra else None,
    )
    model, _ = make_optimizer_and_shard(model=model, device=device, world_size=1)
    load_sparse_checkpoint(model=model, path=ckpt_path)
    load_nonsparse_checkpoint(model=model, device=device, path=ckpt_path)
    model.eval()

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
        total_seconds = _tick() - run_start

    # The first batch pays for CUDA warmup and Triton compilation.
    steady = sorted(batch_seconds[1:] or batch_seconds)
    result = {
        "ckpt_path": ckpt_path,
        "hstu_ultra": hstu_ultra,
        "max_seq_len": model_configs.max_seq_len,
        "num_users": num_users,
        "num_candidates": num_candidates,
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
    logger.info(json.dumps(result, indent=2))
    if output_path:
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
    cleanup()
    return result
