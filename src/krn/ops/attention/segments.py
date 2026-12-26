"""Prepare paired ragged axes independently of the attention computation."""

from collections.abc import Sequence
from itertools import pairwise
from operator import index

import numpy as np

from ... import Feature, Tensor, tensor
from ..._internals.dataclass import node
from ...frontend.memory import DeviceArg
from ..row_schedule import RowWork
from .constants import TENSOR_KEYS, TENSOR_ROWS


@node
class Ranges:
    """Host-only facts that determine the schedule independently of device storage."""

    q_offsets: tuple[int, ...]
    kv_offsets: tuple[int, ...]
    shared: bool
    work: RowWork

    def tile_count(self, rows: int, keys: int) -> int:
        """Number of rectangular tiles issued within individual sequence boundaries."""
        total = 0
        for batch, (first, end) in enumerate(pairwise(self.kv_offsets)):
            queries = self.q_offsets[-1] if self.shared else self.q_offsets[batch + 1] - self.q_offsets[batch]
            total += ((queries + rows - 1) // rows) * ((end - first + keys - 1) // keys)
        return total


@node
class Segments:
    """An immutable schedule over packed query and key ranges."""

    table: Tensor
    ranges: Ranges
    ordering: str = "input"
    tiles: Tensor | None = None

    @property
    def batches(self) -> int:
        return len(self.kv_offsets) - 1

    @property
    def keys(self) -> int:
        return self.kv_offsets[-1]

    @property
    def kv_offsets(self) -> tuple[int, ...]:
        return self.ranges.kv_offsets

    @property
    def minimum_row_heads(self) -> int:
        """Packed TMEM crossover in independent query rows across heads."""
        return 512 if self.work.longest <= TENSOR_KEYS else 256

    def parameters(self) -> tuple[tuple[str, str | int], ...]:
        """Describe logical work and all resident schedule tables."""
        entries = self.work.rows + (self.tiles.shape[0] if self.tiles is not None else 0)
        return (
            *self.work.parameters(),
            ("support", "segments"),
            ("batches", self.batches),
            ("broadcast_q", int(self.shared)),
            ("ordering", self.ordering),
            ("metadata_bytes", 20 * entries),
        )

    @property
    def q_offsets(self) -> tuple[int, ...]:
        return self.ranges.q_offsets

    @property
    def queries(self) -> int:
        return self.q_offsets[-1]

    @property
    def shared(self) -> bool:
        return self.ranges.shared

    @property
    def work(self) -> RowWork:
        return self.ranges.work


def _offsets(values: Sequence[int]) -> tuple[int, ...]:
    if any(isinstance(n, (bool, np.bool_)) for n in values):
        raise TypeError("segment offsets must be integers")
    ends = tuple(map(index, values))
    if len(ends) < 2 or ends[0] != 0 or any(a > b for a, b in pairwise(ends)):
        raise ValueError("segment offsets must start at zero and never decrease")
    if ends[-1] > 2**31 - 1:
        raise ValueError("segment offsets exceed the int32 range")
    return ends


def _tiles(table: np.ndarray, counts: np.ndarray, lengths: np.ndarray, rows: Tensor) -> Tensor | None:
    """One descriptor per query tile, with the live query count in the first column."""
    if not rows.device.target.has(Feature.TENSOR_MEMORY_REDUCTION) or not len(table) or not lengths.all():
        return None
    if not (counts % TENSOR_ROWS).any() and not (lengths % TENSOR_KEYS).any():
        return None
    starts = table[table[:, 1] % TENSOR_ROWS == 0]
    starts[:, 0] = np.minimum(TENSOR_ROWS, counts[starts[:, 0]] - starts[:, 1])
    return tensor(starts, device=rows.device)


def segments(
    q_offsets: Sequence[int],
    kv_offsets: Sequence[int] | None = None,
    *,
    broadcast_q: bool = False,
    device: DeviceArg = None,
) -> Segments:
    """Prepare packed query and key ranges for repeated calls."""
    q = _offsets(q_offsets)
    kv = q if kv_offsets is None else _offsets(kv_offsets)
    batches = len(kv) - 1
    if type(broadcast_q) is not bool or len(q) != (2 if broadcast_q else len(kv)):
        raise ValueError("provide one query segment per KV segment or one shared query with broadcast_q=True")
    rows = q[-1] * batches if broadcast_q else q[-1]
    if rows > 2**31 - 1:
        raise ValueError("packed output exceeds the int32 range")
    counts = np.full(batches, q[-1], dtype=np.int64) if broadcast_q else np.diff(q)
    lengths = np.diff(kv)
    batch = np.repeat(np.arange(batches), counts)
    output = np.arange(rows)
    local = output - (batch * q[-1] if broadcast_q else np.asarray(q)[batch])
    table = np.column_stack((batch, local, output, np.asarray(kv)[batch], lengths[batch])).astype(np.int32)
    work = RowWork(rows, int(counts @ lengths), int(lengths[counts > 0].max(initial=0)))
    data = tensor(table, device=device)
    return Segments(data, Ranges(q, kv, broadcast_q, work), tiles=_tiles(table, counts, lengths, data))
