"""How the rows that a loop folds lie beside those of their neighbours in memory."""

from collections.abc import Callable, Iterable
from itertools import compress
from operator import or_

from ....facts.targets import Target
from ...dataclass import node
from ..ops import Op, TileLoad
from ..regions import Kernel
from ..types import TileType
from ..values import Value
from .constants import ELEMENTWISE
from .digits import has_every_digit


def loaded_bytes(value: Value, source: Callable[[Value], Op | None]) -> int:
    """The bytes in memory of each element the tile `value` is worked out from, 0 where it loads none.

    source: the operation that makes a value, None for one that no load from a tensor made."""
    most, pending, seen = 0, [value], set[int]()
    while pending:
        each = pending.pop()
        op, tile = source(each), each.type
        if each.id in seen or not isinstance(tile, TileType):
            continue
        seen.add(each.id)
        if isinstance(op, TileLoad):
            most = max(1, most, tile.dtype.storage_bytes)
        elif isinstance(op, ELEMENTWISE):
            alike = (isinstance(kind := each.type, TileType) and kind.shape == tile.shape for each in op.operands())
            pending += compress(op.operands(), alike)
    return most


@node
class RowReads:
    """Which of the lines that the rows of a loop read stride through memory, and which are read by many rows.

    A line strides where an axis of its tensor is kept before one that is dropped. Threads of a group that take a row
    each then read the same lines of memory together, and a line that many rows read, as the row of `a` in
    `a[i] @ b[:, j]` over the pairs of i and j, lies in the cache. A block a row gains from neither, and pays for its
    launch."""

    strides: tuple[bool, ...]
    shared: tuple[bool, ...]

    @classmethod
    def of(cls, flat: Kernel, tiles: Iterable[Value]) -> RowReads:
        """The lines that `tiles` are computed from in `flat`, whose rows are the blocks of the grid."""
        made = {result: op for op in flat.body.ops for result in op.results}
        loads: list[TileLoad] = []
        pending, seen = list(tiles), set[int]()
        while pending:
            op = None if (each := pending.pop()).id in seen else made.get(each)
            seen.add(each.id)
            if isinstance(op, TileLoad):
                loads.append(op)
            elif op is not None:
                pending.extend(operand for operand in op.operands() if isinstance(operand.type, TileType))
        strides = (
            any(dropped and not all(load.squeezed[:axis]) for axis, dropped in enumerate(load.squeezed))
            for load in loads
        )
        shared = (not has_every_digit(compress(load.starts, load.squeezed), made) for load in loads)
        return cls(tuple(strides), tuple(shared))

    def exceed(self, rows: int, target: Target) -> bool:
        """Whether `rows` rows that many others read from the cache are more than blocks serve well.

        On an M4 Pro a thread each took the products of 90,000 pairs of rows of 300 in 100 us and a block each in 373,
        and on an M5 Ultra 18 and 87 (2026-12-24). On an RTX 5080 blocks take 24 and threads 55."""
        cached = any(self.shared) and all(map(or_, self.strides, self.shared, strict=True))
        return cached and 0 < target.unit_rows * target.units < rows

    def lie_together(self, rows: int, target: Target) -> bool:
        """Whether `rows` rows stride through memory beside one another, enough for threads to share.

        A group of threads then reads the lines of memory whole. A device without groups needs a row for every core."""
        if not any(self.strides) or not all(map(or_, self.strides, self.shared, strict=True)):
            return False
        return rows >= (target.group_width if target.group_width > 1 else target.thread_slots)
