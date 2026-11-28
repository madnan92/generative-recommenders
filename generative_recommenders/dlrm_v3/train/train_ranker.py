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

# pyre-strict
import argparse
import logging

logging.basicConfig(level=logging.INFO)
import os
import traceback

import gin
import torch
from generative_recommenders.dlrm_v3.checkpoint import load_dmp_checkpoint
from generative_recommenders.dlrm_v3.train.utils import (
    CHECKPOINT_METRICS,
    cleanup,
    eval_loop,
    make_model,
    make_optimizer_and_shard,
    make_train_test_dataloaders,
    setup,
    streaming_train_eval_loop,
    train_eval_loop,
    train_loop,
)
from generative_recommenders.dlrm_v3.utils import MetricsLogger
from torch import multiprocessing as mp
from torchrec.test_utils import get_free_port

logger: logging.Logger = logging.getLogger(__name__)

BEST_CHECKPOINT_FREQUENCY = "best"


def _checkpoint_frequency(value: str) -> int | str:
    return value if value == BEST_CHECKPOINT_FREQUENCY else int(value)


SUPPORTED_CONFIGS = {
    "debug": "debug.gin",
    "kuairand-1k": "kuairand_1k.gin",
    "kuairand-27k": "kuairand_27k.gin",
    "movielens-1m": "movielens_1m.gin",
    "movielens-20m": "movielens_20m.gin",
    "movielens-13b": "movielens_13b.gin",
    "movielens-18b": "movielens_18b.gin",
    "streaming-400m": "streaming_400m.gin",
    "streaming-200b": "streaming_200b.gin",
    "streaming-100b": "streaming_100b.gin",
}


def _main_func(
    rank: int,
    world_size: int,
    master_port: int,
    gin_file: str,
    mode: str,
    hstu_ultra: bool,
    hstu_ultra_fp8: bool,
    dataset_path_prefix: str,
    checkpoint_path: str,
    checkpoint_frequency: int | str | None,
    checkpoint_metric: str | None = None,
    checkpoint_task: str | None = None,
    timing_output: str = "",
    num_epochs: int | None = None,
) -> None:
    device = torch.device(f"cuda:{rank}")
    logger.info(f"rank: {rank}, world_size: {world_size}, device: {device}")
    setup(
        rank=rank,
        world_size=world_size,
        master_port=master_port,
        device=device,
    )
    # parse all arguments
    gin.parse_config_file(gin_file)
    if dataset_path_prefix:
        gin.bind_parameter(
            "make_train_test_dataloaders.new_path_prefix", dataset_path_prefix
        )
    if checkpoint_path:
        gin.bind_parameter("save_dmp_checkpoint.path", checkpoint_path)
    if timing_output:
        gin.bind_parameter("train_loop.profile_timing", True)
        gin.bind_parameter("train_loop.timing_output", timing_output)
        gin.bind_parameter("train_loop.output_trace", False)
    if checkpoint_frequency == BEST_CHECKPOINT_FREQUENCY:
        assert mode == "train", (
            f"--checkpoint-frequency {BEST_CHECKPOINT_FREQUENCY} needs --mode train"
        )
        gin.bind_parameter("train_loop.eval_every_epoch", True)
        gin.bind_parameter("train_loop.checkpoint_on_best_eval", True)
    elif checkpoint_frequency is not None:
        if mode == "train":
            gin.bind_parameter("train_loop.checkpoint_on_best_eval", False)
        loop_name = {
            "train": "train_loop",
            "train-eval": "train_eval_loop",
            "streaming-train-eval": "streaming_train_eval_loop",
        }.get(mode)
        if loop_name is not None:
            gin.bind_parameter(
                f"{loop_name}.checkpoint_frequency", checkpoint_frequency
            )

    if checkpoint_metric is not None:
        gin.bind_parameter("train_loop.checkpoint_metric", checkpoint_metric)
    if checkpoint_task is not None:
        gin.bind_parameter("train_loop.checkpoint_task", checkpoint_task)
    if num_epochs is not None:
        assert mode == "train", "--num-epochs needs --mode train"
        gin.bind_parameter("train_loop.num_epochs", num_epochs)

    model, model_configs, embedding_table_configs = make_model(
        hstu_ultra_stack_name=("hstu_ultra" if hstu_ultra else None),
        hstu_fp8_addmm_fwd=hstu_ultra_fp8,
    )
    model, optimizer = make_optimizer_and_shard(
        model=model, device=device, world_size=world_size
    )
    train_dataloader, test_dataloader = make_train_test_dataloaders(
        hstu_config=model_configs,
        embedding_table_configs=embedding_table_configs,
    )
    metrics = MetricsLogger(
        multitask_configs=model_configs.multitask_configs,
        batch_size=train_dataloader.batch_size,
        window_size=2500,
        device=device,
        rank=rank,
    )
    load_dmp_checkpoint(
        model=model, optimizer=optimizer, metric_logger=metrics, device=device
    )

    # train loop
    try:
        if mode == "train":
            train_loop(
                rank=rank,
                model=model,
                dataloader=train_dataloader,
                eval_dataloader=test_dataloader,
                optimizer=optimizer,
                metric_logger=metrics,
                device=device,
            )
        elif mode == "eval":
            # reinit metrics logger for eval
            metrics = MetricsLogger(
                multitask_configs=model_configs.multitask_configs,
                batch_size=train_dataloader.batch_size,
                window_size=1000,
                device=device,
                rank=rank,
            )
            eval_loop(
                rank=rank,
                model=model,
                dataloader=test_dataloader,
                metric_logger=metrics,
                device=device,
            )
        elif mode == "train-eval":
            train_eval_loop(
                rank=rank,
                model=model,
                train_dataloader=train_dataloader,
                eval_dataloader=test_dataloader,
                optimizer=optimizer,
                metric_logger=metrics,
                device=device,
            )
        elif mode == "streaming-train-eval":
            streaming_train_eval_loop(
                rank=rank,
                model=model,
                optimizer=optimizer,
                metric_logger=metrics,
                device=device,
                hstu_config=model_configs,
                embedding_table_configs=embedding_table_configs,
            )
    except Exception as e:
        logger.info(traceback.format_exc())
        cleanup()
        raise Exception(e)


def get_args():  # pyre-ignore [3]
    """Parse commandline."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="debug", choices=SUPPORTED_CONFIGS.keys(), help="dataset"
    )
    parser.add_argument(
        "--hstu-ultra",
        action="store_true",
        help="use the target-aware HSTU Ultra stack",
    )
    parser.add_argument(
        "--hstu-ultra-fp8",
        action="store_true",
        help="use FP8 projection GEMMs in the HSTU Ultra stack",
    )
    parser.add_argument(
        "--mode",
        default="train",
        choices=["train", "eval", "train-eval", "streaming-train-eval"],
        help="mode",
    )
    parser.add_argument(
        "--dataset-path-prefix",
        default="",
        help="prefix containing the preprocessed dataset directory",
    )
    parser.add_argument(
        "--timing-output",
        default="",
        help="JSONL path for per-epoch phase timing (train mode only)",
    )
    parser.add_argument(
        "--checkpoint-path",
        default="",
        help="directory in which training checkpoints are saved",
    )
    parser.add_argument(
        "--checkpoint-frequency",
        type=_checkpoint_frequency,
        help=(
            "an integer saves a checkpoint after that many training steps; "
            f"'{BEST_CHECKPOINT_FREQUENCY}' (train mode) evaluates after every "
            "epoch and keeps one checkpoint, rewritten when --checkpoint-metric "
            "improves. Defaults to the dataset's gin config"
        ),
    )
    parser.add_argument(
        "--checkpoint-metric",
        choices=sorted(CHECKPOINT_METRICS),
        help="eval metric that decides the best checkpoint (default: gin, accuracy)",
    )
    parser.add_argument(
        "--checkpoint-task",
        help="task whose eval metric is used; default is the mean over all tasks",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        help="number of training epochs (train mode; default: gin)",
    )
    args, unknown_args = parser.parse_known_args()
    logger.warning(f"unknown_args: {unknown_args}")
    return args


def main() -> None:
    args = get_args()
    logger.info(args)
    assert args.dataset in SUPPORTED_CONFIGS, f"Unsupported dataset: {args.dataset}"
    assert args.mode in [
        "train",
        "eval",
        "train-eval",
        "streaming-train-eval",
    ], f"Unsupported mode: {args.mode}"
    WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
    MASTER_PORT = str(get_free_port())
    gin_path = f"{os.path.dirname(__file__)}/gin/{SUPPORTED_CONFIGS[args.dataset]}"

    mp.start_processes(
        _main_func,
        args=(
            WORLD_SIZE,
            MASTER_PORT,
            gin_path,
            args.mode,
            args.hstu_ultra or args.hstu_ultra_fp8,
            args.hstu_ultra_fp8,
            args.dataset_path_prefix,
            args.checkpoint_path,
            args.checkpoint_frequency,
            args.checkpoint_metric,
            args.checkpoint_task,
            args.timing_output,
            args.num_epochs,
        ),
        nprocs=WORLD_SIZE,
        join=True,
        start_method="spawn",
    )


if __name__ == "__main__":
    main()
