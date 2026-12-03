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
Embedding lookups straight from a sparse checkpoint on disk.

The DLRMv3 item table is 1e9 x 512 float16 (931 GiB). MmapEmbedding maps the
checkpoint shards written by torch.distributed.checkpoint and reads only the
rows a request needs, so the table never has to fit in RAM. The values are the
checkpoint's own bytes; a lookup returns what torch.nn.Embedding would return
after a full load.
"""

import io
import logging
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex

logger: logging.Logger = logging.getLogger(__name__)

SPARSE_KEY_PREFIX = "sparse_dict._embedding_collection.embeddings."


@dataclass(frozen=True)
class TableChunk:
    """One saved piece of a table: rows/columns it covers and where its blob is."""

    path: str
    blob_offset: int
    blob_length: int
    row_start: int
    col_start: int
    num_rows: int
    num_cols: int


@dataclass(frozen=True)
class TableLayout:
    num_rows: int
    num_cols: int
    dtype: torch.dtype
    chunks: List[TableChunk]


class _FileWindow(io.RawIOBase):
    """A read-only view of bytes [offset, offset + length) of a file."""

    def __init__(self, path: str, offset: int, length: int) -> None:
        self._file = open(path, "rb")
        self._offset, self._length, self._pos = offset, length, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, pos: int, whence: int = os.SEEK_SET) -> int:
        base = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos, os.SEEK_END: self._length}
        self._pos = max(0, base[whence] + pos)
        return self._pos

    def read(self, size: int = -1) -> bytes:
        remaining = max(0, self._length - self._pos)
        size = remaining if size < 0 else min(size, remaining)
        self._file.seek(self._offset + self._pos)
        data = self._file.read(size)
        self._pos += len(data)
        return data

    def close(self) -> None:
        self._file.close()
        super().close()


def read_sparse_layout(sparse_path: str) -> Dict[str, TableLayout]:
    """Table name -> layout, from the checkpoint's .metadata file."""
    metadata = FileSystemReader(sparse_path).read_metadata()
    layouts: Dict[str, TableLayout] = {}
    for fqn, tensor_metadata in metadata.state_dict_metadata.items():
        if not fqn.startswith(SPARSE_KEY_PREFIX):
            continue
        name = fqn[len(SPARSE_KEY_PREFIX) :].rsplit(".weight", 1)[0]
        chunks = []
        for index, chunk in enumerate(tensor_metadata.chunks):
            info = metadata.storage_data[
                MetadataIndex(fqn=fqn, offset=chunk.offsets, index=index)
            ]
            chunks.append(
                TableChunk(
                    path=os.path.join(sparse_path, info.relative_path),
                    blob_offset=info.offset,
                    blob_length=info.length,
                    row_start=chunk.offsets[0],
                    col_start=chunk.offsets[1],
                    num_rows=chunk.sizes[0],
                    num_cols=chunk.sizes[1],
                )
            )
        layouts[name] = TableLayout(
            num_rows=tensor_metadata.size[0],
            num_cols=tensor_metadata.size[1],
            dtype=tensor_metadata.properties.dtype,
            chunks=chunks,
        )
    return layouts


def load_chunk(chunk: TableChunk) -> torch.Tensor:
    """Reads one chunk fully into memory. For small tables."""
    with open(chunk.path, "rb") as f:
        f.seek(chunk.blob_offset)
        blob = f.read(chunk.blob_length)
    tensor = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    assert tuple(tensor.shape) == (chunk.num_rows, chunk.num_cols)
    return tensor


def load_table(layout: TableLayout) -> torch.Tensor:
    """Assembles a whole table in memory from its chunks."""
    weight = torch.empty((layout.num_rows, layout.num_cols), dtype=layout.dtype)
    for chunk in layout.chunks:
        weight[
            chunk.row_start : chunk.row_start + chunk.num_rows,
            chunk.col_start : chunk.col_start + chunk.num_cols,
        ] = load_chunk(chunk)
    return weight


def chunk_data_offset(chunk: TableChunk, itemsize: int) -> int:
    """Absolute file offset of the chunk's raw tensor bytes.

    A chunk is a torch.save archive: an uncompressed zip whose `data/0` record
    is the tensor storage.
    """
    window = _FileWindow(chunk.path, chunk.blob_offset, chunk.blob_length)
    with zipfile.ZipFile(window) as archive:
        records = [i for i in archive.infolist() if "/data/" in f"/{i.filename}"]
        assert len(records) == 1, f"expected one storage, got {len(records)}"
        record = records[0]
        assert record.compress_type == zipfile.ZIP_STORED
        assert record.file_size == chunk.num_rows * chunk.num_cols * itemsize
        window.seek(record.header_offset)
        header = window.read(30)
        assert header[:4] == b"PK\x03\x04"
        name_length = int.from_bytes(header[26:28], "little")
        extra_length = int.from_bytes(header[28:30], "little")
        data_offset = record.header_offset + 30 + name_length + extra_length
    window.close()
    return chunk.blob_offset + data_offset


class MmapEmbedding(torch.nn.Module):
    """Drop-in for torch.nn.Embedding that reads rows from the checkpoint files.

    Supports tables saved in row-wise chunks that each span every column.
    """

    def __init__(self, layout: TableLayout, num_threads: int = 32) -> None:
        super().__init__()
        self.num_embeddings: int = layout.num_rows
        self.embedding_dim: int = layout.num_cols
        self._dtype: torch.dtype = layout.dtype
        np_dtype = torch.empty(0, dtype=layout.dtype).numpy().dtype
        chunks = sorted(layout.chunks, key=lambda c: c.row_start)
        self._row_starts: np.ndarray = np.asarray([c.row_start for c in chunks])
        self._maps: List[np.memmap] = []
        expected_start = 0
        for chunk in chunks:
            assert chunk.col_start == 0 and chunk.num_cols == layout.num_cols
            assert chunk.row_start == expected_start, "chunks must tile the rows"
            expected_start += chunk.num_rows
            self._maps.append(
                np.memmap(
                    chunk.path,
                    dtype=np_dtype,
                    mode="r",
                    offset=chunk_data_offset(chunk, np_dtype.itemsize),
                    shape=(chunk.num_rows, chunk.num_cols),
                )
            )
        assert expected_start == layout.num_rows
        self._pool = ThreadPoolExecutor(max_workers=num_threads)
        self._num_threads: int = num_threads

    def _gather(self, job: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        out, positions, ids = job
        chunk_ids = np.searchsorted(self._row_starts, ids, side="right") - 1
        for chunk_id in np.unique(chunk_ids):
            mask = chunk_ids == chunk_id
            rows = ids[mask] - self._row_starts[chunk_id]
            out[positions[mask]] = self._maps[chunk_id][rows]

    def _fetch(self, unique_ids: np.ndarray) -> np.ndarray:
        """Rows of the table for sorted, distinct ids."""
        rows = np.empty((unique_ids.size, self.embedding_dim), dtype=self._maps[0].dtype)
        positions = np.arange(unique_ids.size)
        num_jobs = max(1, min(self._num_threads, unique_ids.size // 256))
        jobs = [
            (rows, p, i)
            for p, i in zip(
                np.array_split(positions, num_jobs), np.array_split(unique_ids, num_jobs)
            )
        ]
        list(self._pool.map(self._gather, jobs))
        return rows

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        ids = input.detach().cpu().numpy().reshape(-1)
        unique_ids, inverse = np.unique(ids, return_inverse=True)
        assert unique_ids.size == 0 or (
            unique_ids[0] >= 0 and unique_ids[-1] < self.num_embeddings
        )
        rows = self._fetch(unique_ids)
        return torch.from_numpy(rows[inverse]).view(*input.shape, self.embedding_dim)


PACKED_IDS = "ids.npy"
PACKED_ROWS = "rows.npy"


def pack_rows(layout: TableLayout, ids: np.ndarray, out_dir: str) -> None:
    """Copies the rows of `ids` (sorted, distinct) into one contiguous file.

    The rows a workload touches are scattered over the table, one 4 KB page
    each; packed, they take a quarter of the page cache.
    """
    assert np.all(np.diff(ids) > 0), "ids must be sorted and distinct"
    table = MmapEmbedding(layout)
    os.makedirs(out_dir, exist_ok=True)
    rows = np.lib.format.open_memmap(
        os.path.join(out_dir, PACKED_ROWS),
        mode="w+",
        dtype=table._maps[0].dtype,
        shape=(ids.size, layout.num_cols),
    )
    step = 1 << 20
    for start in range(0, ids.size, step):
        rows[start : start + step] = table._fetch(ids[start : start + step])
        if (start // step) % 10 == 0:
            logger.warning(f"packed {min(start + step, ids.size):,} of {ids.size:,} rows")
    rows.flush()
    np.save(os.path.join(out_dir, PACKED_IDS), ids)


class PackedRowsEmbedding(MmapEmbedding):
    """MmapEmbedding that serves the ids of a `pack_rows` directory from the
    packed file and every other id from the checkpoint files."""

    def __init__(
        self, layout: TableLayout, packed_dir: str, num_threads: int = 32
    ) -> None:
        super().__init__(layout, num_threads=num_threads)
        self._packed_ids: np.ndarray = np.load(os.path.join(packed_dir, PACKED_IDS))
        self._packed_rows: np.ndarray = np.load(
            os.path.join(packed_dir, PACKED_ROWS), mmap_mode="r"
        )
        assert self._packed_rows.shape == (self._packed_ids.size, layout.num_cols)
        assert self._packed_rows.dtype == self._maps[0].dtype

    def _gather(self, job: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        out, positions, ids = job
        slots = np.searchsorted(self._packed_ids, ids)
        slots[slots == self._packed_ids.size] = 0
        packed = self._packed_ids[slots] == ids
        out[positions[packed]] = self._packed_rows[slots[packed]]
        if not packed.all():
            super()._gather((out, positions[~packed], ids[~packed]))
