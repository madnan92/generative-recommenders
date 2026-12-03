#!/usr/bin/env python3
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
Copy the item_id embedding rows the accuracy test looks up into one contiguous
file, so they fit in memory when the 931 GiB table does not.

  python scripts/dlrm_v3/pack_item_rows.py --output /dev/shm/dlrm_v3_item_rows

Needs logs/dlrm_v3/request_item_ids.npy from
  scripts/dlrm_v3/request_stats.py --item-ids-output ...
The result is 98.1M rows, 100 GB. Pass it to the benchmark with
  PACKED_ITEM_ROWS=<dir> scripts/dlrm_v3/accuracy_streaming_100b.sh
"""

import argparse
import logging
import os

import numpy as np
from generative_recommenders.dlrm_v3.inference.mmap_sparse import (
    pack_rows,
    read_sparse_layout,
)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=f"{REPO}/ckpts/dlrm-v3-streaming-100b")
    parser.add_argument("--item-ids", default=f"{REPO}/logs/dlrm_v3/request_item_ids.npy")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    layout = read_sparse_layout(f"{args.checkpoint}/sparse/")["item_id"]
    pack_rows(layout, np.load(args.item_ids), args.output)


if __name__ == "__main__":
    main()
