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
Inference entry point for checkpoints trained with main.py.

Pass the gin config the checkpoint was trained with:

  CUDA_VISIBLE_DEVICES=0 python3 infer.py \
    --gin_config_file=configs/ml-1m/hstu-sampled-softmax-n128-final.gin \
    --ckpt_path=ckpts/ml-1m-l200/<checkpoint>

Attention runs through dense torch.einsum by default. Pass
--attention_kernel=triton (or hammer_pytorch, or another HammerKernel name) to
dispatch through generative_recommenders.ops.hstu_attention instead; this needs
a checkpoint trained without the relative attention bias ("-norab").
"""

import logging
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"  # Hide excessive tensorflow debug messages
import sys

import fbgemm_gpu  # noqa: F401, E402
import gin
from absl import app, flags
from generative_recommenders.research.trainer.infer import EINSUM_KERNEL, infer_fn

logging.basicConfig(stream=sys.stdout, level=logging.INFO)

flags.DEFINE_string("gin_config_file", None, "Config the checkpoint was trained with.")
flags.DEFINE_string("ckpt_path", None, "Checkpoint written by main.py.")
flags.DEFINE_string(
    "attention_kernel",
    EINSUM_KERNEL,
    "'einsum', or a HammerKernel name such as 'triton' or 'hammer_pytorch'.",
)
flags.DEFINE_string("output", "", "Optional path for the JSON result.")
flags.mark_flags_as_required(["gin_config_file", "ckpt_path"])
FLAGS = flags.FLAGS  # pyre-ignore [5]


def _main(argv) -> None:  # pyre-ignore [2]
    gin.parse_config_file(FLAGS.gin_config_file)
    infer_fn(
        ckpt_path=FLAGS.ckpt_path,
        attention_kernel=FLAGS.attention_kernel,
        output_path=FLAGS.output,
    )


def main() -> None:
    app.run(_main)


if __name__ == "__main__":
    main()
