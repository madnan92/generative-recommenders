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

"""Inference for checkpoints written by research/trainer/train.py."""

import inspect
import json
import logging
import statistics
import time
from typing import Any, Dict, List

import gin
import torch
from generative_recommenders.research.data.eval import (
    eval_metrics_v2_from_tensors,
    get_eval_state,
)
from generative_recommenders.research.data.reco_dataset import get_reco_dataset
from generative_recommenders.research.indexing.utils import get_top_k_module
from generative_recommenders.research.modeling.sequential.features import (
    movielens_seq_features_from_row,
)
from generative_recommenders.research.trainer.data_loader import create_data_loader
from generative_recommenders.research.trainer.train import (
    build_model,
    build_negatives_sampler,
    train_fn,
)

EINSUM_KERNEL = "einsum"
_DDP_PREFIX = "module."
_REL_ATTN_BIAS_KEY = "_rel_attn_bias"


def _train_cfg(name: str) -> Any:
    """Value train_fn would see for `name`: the gin binding, else its default."""
    try:
        return gin.query_parameter(f"train_fn.{name}")
    except ValueError:
        return inspect.signature(train_fn).parameters[name].default


def _load_model_state(ckpt_path: str) -> Dict[str, torch.Tensor]:
    state = torch.load(ckpt_path, map_location="cpu")["model_state_dict"]
    return {k.removeprefix(_DDP_PREFIX): v for k, v in state.items()}


def _percentile(sorted_values: List[float], q: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def infer_fn(
    ckpt_path: str,
    attention_kernel: str = EINSUM_KERNEL,
    output_path: str = "",
    device: int = 0,
) -> Dict[str, Any]:
    """Scores a trained checkpoint on the eval split and reports metrics and latency.

    The gin config used for training must already be parsed. `attention_kernel`
    is "einsum" for the dense torch.einsum path, or a HammerKernel name
    ("triton", "hammer_pytorch", ...) to dispatch through ops.hstu_attention.
    """
    enable_tf32 = _train_cfg("enable_tf32")
    torch.backends.cuda.matmul.allow_tf32 = enable_tf32
    torch.backends.cudnn.allow_tf32 = enable_tf32

    state = _load_model_state(ckpt_path)
    has_rel_attn_bias = any(_REL_ATTN_BIAS_KEY in k for k in state)
    if attention_kernel != EINSUM_KERNEL and has_rel_attn_bias:
        raise ValueError(
            f"{ckpt_path} was trained with the relative attention bias, which "
            f"HammerKernel attention ({attention_kernel}) does not implement. "
            f"Use --attention_kernel={EINSUM_KERNEL} or a -norab checkpoint."
        )
    with gin.unlock_config():
        gin.bind_parameter("hstu_encoder.attention_kernel", attention_kernel)
        gin.bind_parameter(
            "hstu_encoder.enable_relative_attention_bias", has_rel_attn_bias
        )

    gr_output_length = _train_cfg("gr_output_length")
    dataset = get_reco_dataset(
        dataset_name=_train_cfg("dataset_name"),
        max_sequence_length=_train_cfg("max_sequence_length"),
        chronological=True,
        positional_sampling_ratio=_train_cfg("positional_sampling_ratio"),
    )
    model, _ = build_model(
        dataset=dataset,
        main_module=_train_cfg("main_module"),
        embedding_module_type=_train_cfg("embedding_module_type"),
        item_embedding_dim=_train_cfg("item_embedding_dim"),
        interaction_module_type=_train_cfg("interaction_module_type"),
        user_embedding_norm=_train_cfg("user_embedding_norm"),
        dropout_rate=_train_cfg("dropout_rate"),
        gr_output_length=gr_output_length,
    )
    model.load_state_dict(state, strict=True)
    float_dtype = torch.bfloat16 if _train_cfg("main_module_bf16") else None
    if float_dtype is not None:
        model = model.to(float_dtype)
    model = model.to(device).eval()
    negatives_sampler = build_negatives_sampler(
        dataset=dataset,
        model=model,
        sampling_strategy=_train_cfg("sampling_strategy"),
        item_l2_norm=_train_cfg("item_l2_norm"),
        l2_norm_eps=_train_cfg("l2_norm_eps"),
    ).to(device)

    _, data_loader = create_data_loader(
        dataset.eval_dataset,
        batch_size=_train_cfg("eval_batch_size"),
        world_size=1,
        rank=0,
        shuffle=False,
    )

    def _tick() -> float:
        torch.cuda.synchronize(device)
        return time.perf_counter()

    metrics: Dict[str, List[torch.Tensor]] = {}
    batch_seconds: List[float] = []
    num_users = 0
    with torch.inference_mode():
        eval_state = get_eval_state(
            model=model,
            all_item_ids=dataset.all_item_ids,
            negatives_sampler=negatives_sampler,
            top_k_module_fn=lambda item_embeddings, item_ids: get_top_k_module(
                top_k_method=_train_cfg("top_k_method"),
                model=model,
                item_embeddings=item_embeddings,
                item_ids=item_ids,
            ),
            device=device,
            float_dtype=float_dtype,
        )
        run_start = _tick()
        for row in data_loader:
            seq_features, target_ids, target_ratings = movielens_seq_features_from_row(
                row, device=device, max_output_length=gr_output_length + 1
            )
            batch_start = _tick()
            batch_metrics = eval_metrics_v2_from_tensors(
                eval_state,
                model,
                seq_features,
                target_ids=target_ids,
                target_ratings=target_ratings,
                user_max_batch_size=_train_cfg("eval_user_max_batch_size"),
                dtype=float_dtype,
            )
            batch_seconds.append(_tick() - batch_start)
            num_users += target_ids.size(0)
            for k, v in batch_metrics.items():
                metrics.setdefault(k, []).append(v)
        total_seconds = _tick() - run_start

    # The first batch pays for CUDA warmup and any Triton compilation.
    steady = sorted(batch_seconds[1:] or batch_seconds)
    result = {
        "ckpt_path": ckpt_path,
        "attention_kernel": attention_kernel,
        "relative_attention_bias": has_rel_attn_bias,
        "num_users": num_users,
        "num_batches": len(batch_seconds),
        "total_s": total_seconds,
        "users_per_s": num_users / total_seconds,
        "first_batch_ms": batch_seconds[0] * 1e3,
        "batch_ms_mean": statistics.mean(steady) * 1e3,
        "batch_ms_p50": _percentile(steady, 0.50) * 1e3,
        "batch_ms_p99": _percentile(steady, 0.99) * 1e3,
        "metrics": {
            k: torch.cat(v, dim=-1).float().mean().item() for k, v in metrics.items()
        },
    }
    logging.info(json.dumps(result, indent=2))
    if output_path:
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)
    return result
