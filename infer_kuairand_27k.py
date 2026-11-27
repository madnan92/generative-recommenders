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

"""
Inference entry point for KuaiRand-27K checkpoints trained with
generative_recommenders/dlrm_v3/train/train_ranker.py.

Scores the held-out users (the eval split the trainer uses) and reports AUC,
GAUC, NE, logloss and accuracy per task, plus latency:

  CUDA_VISIBLE_DEVICES=0 python3 infer_kuairand_27k.py \
    --ckpt_path=ckpts/kuairand-27k-ultra-16k-bf16/best \
    --output=logs/kuairand/infer_27k.json

Pass --nohstu_ultra for a checkpoint trained without --hstu-ultra.
"""

import logging
import os
import sys

import gin
from absl import app, flags
from generative_recommenders.dlrm_v3.train.infer import infer_fn

logging.basicConfig(stream=sys.stdout, level=logging.INFO)

_REPO = os.path.dirname(os.path.abspath(__file__))

flags.DEFINE_string(
    "gin_config_file",
    os.path.join(
        _REPO, "generative_recommenders/dlrm_v3/train/gin/kuairand_27k.gin"
    ),
    "Config the checkpoint was trained with.",
)
flags.DEFINE_string(
    "ckpt_path", None, "Checkpoint directory written by train_ranker.py."
)
flags.DEFINE_string(
    "dataset_path_prefix", _REPO, "Directory that contains data/KuaiRand-27K."
)
flags.DEFINE_bool("hstu_ultra", True, "Checkpoint was trained with --hstu-ultra.")
flags.DEFINE_integer("num_batches", None, "Stop after this many batches.")
flags.DEFINE_string("output", "", "Optional path for the JSON result.")
flags.mark_flags_as_required(["ckpt_path"])
FLAGS = flags.FLAGS  # pyre-ignore [5]


def _main(argv) -> None:  # pyre-ignore [2]
    gin.parse_config_file(FLAGS.gin_config_file)
    infer_fn(
        ckpt_path=os.path.abspath(FLAGS.ckpt_path),
        dataset_path_prefix=FLAGS.dataset_path_prefix,
        hstu_ultra=FLAGS.hstu_ultra,
        num_batches=FLAGS.num_batches,
        output_path=FLAGS.output,
    )


def main() -> None:
    app.run(_main)


if __name__ == "__main__":
    main()
