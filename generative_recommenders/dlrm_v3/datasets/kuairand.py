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
import json
import time
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from generative_recommenders.dlrm_v3.datasets.dataset import DLRMv3RandomDataset
from generative_recommenders.dlrm_v3.datasets.utils import (
    select_uih_indices,
    separate_uih_candidates,
)
from generative_recommenders.modules.dlrm_hstu import DlrmHSTUConfig
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


def process_and_hash_x(x: Any, hash_size: int) -> Any:
    if isinstance(x, str):
        x = json.loads(x)
    if isinstance(x, list):
        return [x_i % hash_size for x_i in x]
    else:
        return x % hash_size


class DLRMv3KuaiRandDataset(DLRMv3RandomDataset):
    def __init__(
        self,
        hstu_config: DlrmHSTUConfig,
        embedding_config: Dict[str, Any],
        seq_logs_file: str,
        is_inference: bool,
        uih_selection: str = "recent",
        uih_source_seq_len: Optional[int] = None,
        uih_selection_seed: int = 0,
        **kwargs,
    ) -> None:
        """
        Args:
            uih_selection: How to pick history items when a user has more than
                the window holds, see `select_uih_indices`.
            uih_source_seq_len: Window, in tokens, that the selection draws
                from. Defaults to the whole history.
            uih_selection_seed: Seed for the "recent_random" selection.
        """
        super().__init__(hstu_config=hstu_config, is_inference=is_inference)
        self._uih_selection: str = uih_selection
        self._uih_selection_seed: int = uih_selection_seed
        self._uih_source_len: Optional[int] = (
            None
            if uih_source_seq_len is None
            else uih_source_seq_len - (self._max_seq_len - self._max_uih_len)
        )
        self.seq_logs_frame: pd.DataFrame = pd.read_csv(seq_logs_file, delimiter=",")
        # apply hashing from embedding table config
        for key, table in embedding_config.items():
            assert key in self.seq_logs_frame.columns, (
                "Rename key in embedding table configs!"
            )
            hash_size = table.num_embeddings
            self.seq_logs_frame[key] = self.seq_logs_frame[key].apply(
                partial(process_and_hash_x, hash_size=hash_size)
            )

    def get_item_count(self):
        return len(self.seq_logs_frame)

    def unload_query_samples(self, sample_list):
        self.items_in_memory = {}

    def load_query_samples(self, sample_list):
        max_num_candidates = (
            self._max_num_candidates_inference
            if self._is_inference
            else self._max_num_candidates
        )
        self.items_in_memory = {}
        for idx in sample_list:
            data = self.seq_logs_frame.iloc[idx]
            if len(data.video_id) <= max_num_candidates:
                continue
            sample = self.load_item(data, max_num_candidates)
            self.items_in_memory[idx] = sample

        self.last_loaded = time.time()

    def load_item(self, data, max_num_candidates):
        with torch.profiler.record_function("load_item"):
            uih, candidates = self.load_uih(data, max_num_candidates)
            return (
                self.build_uih_kjt(data, uih),
                self.build_candidates_kjt(*candidates, query_time=max(uih[2])),
            )

    def load_uih(
        self, data, max_num_candidates: int
    ) -> Tuple[Tuple[List[int], ...], Tuple[List[int], ...]]:
        """
        Splits a user's sequence into history and candidates and applies the
        history selection.

        Returns:
            (video ids, action weights, timestamps, watch times) of the kept
            history, and (video ids, action weights, watch times) of the
            candidates.
        """
        video_history_uih, video_history_candidates = separate_uih_candidates(
            data.video_id,
            candidates_max_seq_len=max_num_candidates,
        )
        action_weights_uih, action_weights_candidates = separate_uih_candidates(
            data.action_weights,
            candidates_max_seq_len=max_num_candidates,
        )
        timestamps_uih, _ = separate_uih_candidates(
            data.time_ms,
            candidates_max_seq_len=max_num_candidates,
        )
        watch_time_uih, watch_time_candidates = separate_uih_candidates(
            data.play_time_ms,
            candidates_max_seq_len=max_num_candidates,
        )
        uih_seq_len = len(video_history_uih)
        assert uih_seq_len == len(timestamps_uih), (
            "history len differs from timestamp len."
        )
        assert uih_seq_len == len(action_weights_uih), (
            "history len differs from weights len."
        )
        assert uih_seq_len == len(watch_time_uih), (
            "history len differs from watch time len."
        )

        # Sequences are in ascending time order. The default selection keeps
        # the items closest to the candidates, not the oldest ones.
        uih = (video_history_uih, action_weights_uih, timestamps_uih, watch_time_uih)
        kept = select_uih_indices(
            length=uih_seq_len,
            budget=self._max_uih_len,
            strategy=self._uih_selection,
            source_len=self._uih_source_len,
            seed=self._uih_selection_seed + int(data["user_id"]),
        )
        if len(kept) < uih_seq_len:
            uih = tuple([feature[i] for i in kept] for feature in uih)
        return uih, (
            video_history_candidates,
            action_weights_candidates,
            watch_time_candidates,
        )

    def build_uih_kjt(self, data, uih: Tuple[List[int], ...]) -> KeyedJaggedTensor:
        video_history_uih, action_weights_uih, timestamps_uih, watch_time_uih = uih
        uih_seq_len = len(video_history_uih)
        uih_kjt_values: List[int] = []
        uih_kjt_lengths: List[int] = []
        for name, length in self._contextual_feature_to_max_length.items():
            uih_kjt_values.append(data[name])
            uih_kjt_lengths.append(length)
        uih_kjt_values.extend(
            video_history_uih + timestamps_uih + action_weights_uih + watch_time_uih
        )
        uih_kjt_lengths.extend(
            [uih_seq_len]
            * (len(self._uih_keys) - len(self._contextual_feature_to_max_length))
        )
        return KeyedJaggedTensor(
            keys=self._uih_keys,
            lengths=torch.tensor(uih_kjt_lengths).long(),
            values=torch.tensor(uih_kjt_values).long(),
        )

    def build_candidates_kjt(
        self,
        video_ids: List[int],
        action_weights: List[int],
        watch_times: List[int],
        query_time: int,
    ) -> KeyedJaggedTensor:
        num_candidates = len(video_ids)
        return KeyedJaggedTensor(
            keys=self._candidates_keys,
            lengths=torch.full((len(self._candidates_keys),), num_candidates).long(),
            values=torch.tensor(
                video_ids + action_weights + watch_times + [query_time] * num_candidates
            ).long(),
        )
