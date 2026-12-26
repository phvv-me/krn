"""The rewrite that lets one block hold several rows, each on a group of lanes of its own."""

from collections.abc import Callable, Iterable
from dataclasses import replace

from ....compiler.dtypes import I32
from ...arithmetic import ceildiv
from ..builder import Builder, Rewriter
from ..ops import AllocLocal, AllocShared, Axis, Barrier, BarrierScope, Index, IndexKind, Load, Op, Store
from ..regions import Kernel, Launch, max_id
from ..types import INDEX
from ..values import Ids, Value

EXTENTS = (IndexKind.GRID_DIM, IndexKind.BLOCK_DIM)
PART_BYTES = 64


def padded(op: AllocShared) -> int:
    """The elements that a row's part of the shared array `op` takes, whole steps of `PART_BYTES`."""
    step = max(1, PART_BYTES // max(1, op.dtype.storage_bytes))
    return ceildiv(op.count, step) * step


class Packer(Rewriter):
    """A row's block becomes a group of lanes of a wider one, its threads the lanes, and its shared arrays parts of
    wider ones.

    lanes: the lanes of a group.
    groups: the rows a block holds."""

    def __init__(self, lanes: int, groups: int) -> None:
        self.lanes, self.groups = lanes, groups

    def run(self, kernel: Kernel) -> Kernel:
        self.kernel, self.env = kernel, {}
        self.builder = builder = Builder(Ids(max_id(kernel) + 1))
        shared = self._shared(kernel)
        ahead = [op for op in kernel.body.ops if shared.intersection(op.results)]
        self.parts = {op.results[0]: padded(op) for op in ahead if isinstance(op, AllocShared)}
        ahead = [replace(op, count=padded(op) * self.groups) if isinstance(op, AllocShared) else op for op in ahead]
        with builder.region(kernel.body.args) as scope:
            self._each(ahead, self.copy)
            groups, rows = builder.const(self.groups, INDEX), kernel.launch.grid[0]
            self.rows = rows if rows.type == INDEX else builder.cast(rows, INDEX)
            self.group = builder.cast(builder.index(IndexKind.GROUP_ID, type_=I32), INDEX)
            self.row = builder.add(builder.mul(builder.index(IndexKind.BLOCK_ID), groups), self.group)
            with builder.if_(builder.lt(self.row, self.rows)) as branch, branch.then():
                self._each((op for op in kernel.body.ops if not shared.intersection(op.results)), self.visit)
            grid = builder.ceil_div(self.rows, groups, name="row_blocks")
            block = builder.derived("a group a row", self.groups * self.lanes, INDEX, name="row_threads")
        return replace(kernel, body=scope.region, launch=Launch((grid,), (block,)))

    def visit_Barrier(self, op: Barrier) -> None:
        self.builder.emit(replace(op, scope=BarrierScope.GROUP))

    def visit_Index(self, op: Index) -> None:
        result = op.results[0]
        with self.builder.at(op.span):
            value = self._placed(op)
            self.bind(result, value if value.type == result.type else self.builder.cast(value, result.type))

    def visit_Load(self, op: Load) -> None:
        self._shift(op)

    def visit_Store(self, op: Store) -> None:
        self._shift(op)

    def _shift(self, op: Load | Store) -> None:
        """Emits `op`, in the part of its row's group where it reads or writes a shared array."""
        index = self.lookup(op.index)
        if op.ptr in self.parts:
            part = self.builder.mul(self.group, self.builder.const(self.parts[op.ptr], INDEX))
            index = self.builder.add(index, part if index.type == INDEX else self.builder.cast(part, index.type))
        self.builder.emit(replace(op, index=index).map_operands(self.lookup))

    @staticmethod
    def _each(operations: Iterable[Op], take: Callable[[Op], None]) -> None:
        for op in operations:
            take(op)

    def _placed(self, op: Index) -> Value:
        """What the index `op` of a row's own block is in the block that several rows share."""
        counts = {IndexKind.BLOCK_DIM: self.lanes, IndexKind.GROUP_ID: 0}
        if op.kind.has_axis and op.axis is not Axis.X:
            return self.builder.const(int(op.kind in EXTENTS), INDEX)
        if op.kind in counts:
            return self.builder.const(counts[op.kind], INDEX)
        rows = {IndexKind.BLOCK_ID: self.row, IndexKind.BLOCK_RANK: self.row, IndexKind.GRID_DIM: self.rows}
        return rows[op.kind] if op.kind in rows else self.builder.index(IndexKind.LANE_ID, type_=I32)

    @staticmethod
    def _shared(kernel: Kernel) -> set[Value]:
        """What the grid is computed from, which every group needs, and the arrays a thread or its block owns."""
        made = {result: op for op in kernel.body.ops for result in op.results}
        found = {result for result, op in made.items() if isinstance(op, AllocLocal | AllocShared)}
        pending = list(kernel.launch.grid)
        while pending:
            if (value := pending.pop()) in made and value not in found:
                found.update(made[value].results)
                pending += made[value].operands()
        return found
