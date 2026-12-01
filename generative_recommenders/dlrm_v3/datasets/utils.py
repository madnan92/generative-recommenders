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
Utility functions for dataset processing.

This module provides helper functions for parsing and processing data
in the DLRMv3 dataset pipeline.
"""

import json
from typing import List, Optional, Tuple

import numpy as np


def json_loads(
    x: str | int | List[int],
) -> List[int]:
    """
    Parse a JSON-like string into a list of integers.

    Handles multiple input formats including JSON arrays, comma-separated
    strings, and single values.

    Args:
        x: Input that can be a JSON array string, a single integer,
           or already a list of integers.

    Returns:
        List of integers parsed from the input.
    """
    if isinstance(x, str):
        if x[0] != "[" and x[-1] != "]":
            x = "[" + x + "]"
        y = json.loads(x)
    else:
        y = x
    # pyrefly: ignore [bad-argument-type]
    y_list = [y] if type(y) == int else list(y)
    return y_list


def separate_uih_candidates(
    x: str | int | List[int],
    candidates_max_seq_len: int,
) -> Tuple[List[int], List[int]]:
    """
    Separate a sequence into user interaction history (UIH) and candidates.

    Splits the input sequence such that the last `candidates_max_seq_len`
    elements become candidates and the rest become UIH.

    Args:
        x: Input sequence as JSON string, single int, or list of ints.
        candidates_max_seq_len: Number of items at the end to use as candidates.

    Returns:
        Tuple of (uih, candidates) where both are lists of integers.
    """
    if isinstance(x, str):
        if x[0] != "[" and x[-1] != "]":
            x = "[" + x + "]"
        y = json.loads(x)
    else:
        y = x
    # pyrefly: ignore [bad-argument-type]
    y_list = [y] if type(y) == int else list(y)
    candidates, uih = (
        y_list[-candidates_max_seq_len:],
        y_list[:-candidates_max_seq_len],
    )
    return uih, candidates


UIH_SELECTIONS = ("recent", "recent_random", "recent_oldest")


def select_uih_indices(
    length: int,
    budget: int,
    strategy: str = "recent",
    source_len: Optional[int] = None,
    seed: int = 0,
) -> List[int]:
    """
    Pick which history positions to keep when a sequence exceeds the budget.

    The sequence is in ascending time order. Selection is made inside the
    source window, the newest `source_len` positions (all of them if None),
    and the result is ascending so the kept items stay in time order.

    Args:
        length: Length of the full history.
        budget: Maximum number of positions to keep.
        strategy: "recent" keeps the newest `budget`. "recent_random" keeps the
            newest half and a uniform sample of the rest of the window.
            "recent_oldest" keeps the newest half and the oldest of the window.
        source_len: Size of the source window.
        seed: Seed for "recent_random".

    Returns:
        Ascending list of positions to keep.
    """
    assert strategy in UIH_SELECTIONS, f"unknown uih selection {strategy}"
    start = 0 if source_len is None else max(0, length - source_len)
    if length - start <= budget:
        return list(range(start, length))
    if strategy == "recent":
        return list(range(length - budget, length))
    num_recent = budget // 2
    num_other = budget - num_recent
    recent_start = length - num_recent
    if strategy == "recent_oldest":
        other = list(range(start, start + num_other))
    else:
        rng = np.random.default_rng(seed)
        picked = rng.choice(recent_start - start, size=num_other, replace=False)
        other = (np.sort(picked) + start).tolist()
    return other + list(range(recent_start, length))


def maybe_truncate_seq(
    y: List[int],
    max_seq_len: int,
    keep_last: bool = False,
) -> List[int]:
    """
    Truncate a sequence if it exceeds the maximum length.

    Args:
        y: Input sequence to potentially truncate.
        max_seq_len: Maximum allowed sequence length.
        keep_last: Keep the last max_seq_len elements instead of the first.

    Returns:
        The input sequence, truncated to max_seq_len if necessary.
    """
    y_len = len(y)
    if y_len > max_seq_len:
        y = y[-max_seq_len:] if keep_last else y[:max_seq_len]
    return y
