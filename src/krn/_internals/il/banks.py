"""The bank conflicts of a kernel's block-shared accesses, read from the IL before any device runs."""

import operator
from collections import defaultdict
from collections.abc import Callable, Mapping

from krn.compiler.ir import Op as Arith

from ...facts.targets import Target
from . import ops
from .ops import Axis, IndexKind
from .regions import Decision, Kernel, kernel_ops
from .types import PtrType, Space, VecType, element
from .values import Value

WORD_BYTES = 4  # the width of a bank; a warp's access is served in phases of one word a bank

ARITH: Mapping[Arith, Callable[[int, int], int]] = {
    Arith.ADD: operator.add,
    Arith.SUB: operator.sub,
    Arith.MUL: operator.mul,
    Arith.DIV: operator.floordiv,
    Arith.MOD: operator.mod,
    Arith.AND: operator.and_,
    Arith.OR: operator.or_,
    Arith.XOR: operator.xor,
    Arith.SHL: operator.lshift,
    Arith.SHR: operator.rshift,
}


class Banks:
    """Which block-shared accesses of a kernel meet one bank at several words from the lanes of one warp, and so take
    as many turns. Each index the passes build is an expression of the thread's rank, constants and loop indices, so
    it is evaluated for every lane of the first warp, at the first block and the first trip of each loop; an index that
    reads a launch value or memory is left out, and so is a target that names no banks."""

    def __init__(self, kernel: Kernel, target: Target) -> None:
        self.target = target
        self.ops = list(kernel_ops(kernel))
        self.producer = {result.id: op for op in self.ops for result in op.results}
        self.starts = {op.body.args[0].id: op.start for op in self.ops if isinstance(op, ops.For)}
        self.block = kernel.launch.block
        self.memo: dict[tuple[int, int], int | None] = {}

    def decisions(self) -> tuple[Decision, ...]:
        """A decision for each access whose lanes take more than one turn, naming the turns and the busiest bank."""
        if not self.target.shared_banks:
            return ()
        found = []
        for op in self.ops:
            if isinstance(op, ops.Load | ops.Store) and self._shared(op.ptr) and (busiest := self._busiest(op)):
                turns, bank = busiest
                where = "" if op.span is None else f" at line {op.span.line}"
                found.append(
                    Decision(
                        "banks",
                        f"{op.mnemonic} of block-shared memory in {turns} turns{where}",
                        f"the {self.target.warp_size} lanes of the first warp meet {turns} words of bank {bank} on "
                        f"the first trip, where one turn needs each bank's words at most once",
                        op.span,
                        value=str(turns),
                    )
                )
        return tuple(found)

    def _busiest(self, op: ops.Load | ops.Store) -> tuple[int, int] | None:
        """The turns the access takes and its busiest bank, where it takes more than one: a lane moving `width` bytes
        takes `width / 4` words, and a phase serves the lanes whose words fill the banks once."""
        found = [self._lane(op.index, lane) for lane in range(self.target.warp_size)]
        indices = [index for index in found if index is not None]
        if len(indices) < len(found):
            return None
        kind = op.results[0].type if isinstance(op, ops.Load) else op.value.type
        count = kind.n if isinstance(kind, VecType) else 1
        size = max(element(op.ptr.type).storage_bytes, 1)
        words = max(1, size * count // WORD_BYTES)
        phase = max(1, self.target.shared_banks // words)
        worst = (1, 0)
        for first in range(0, len(indices), phase):
            banks: defaultdict[int, set[int]] = defaultdict(set)
            for index in indices[first : first + phase]:
                start = index * size // WORD_BYTES
                for word in range(start, start + words):
                    banks[word % self.target.shared_banks].add(word)
            bank, held = max(banks.items(), key=lambda pair: len(pair[1]))
            worst = max(worst, (len(held), bank))
        return worst if worst[0] > 1 else None

    def _shared(self, ptr: Value) -> bool:
        return isinstance(ptr.type, PtrType) and ptr.type.space is Space.SHARED

    def _lane(self, value: Value, lane: int) -> int | None:
        key = (value.id, lane)
        if key not in self.memo:
            self.memo[key] = self._evaluate(value, lane)
        return self.memo[key]

    def _evaluate(self, value: Value, lane: int) -> int | None:
        """`value` in thread `lane` of the first block, at the first trip of each loop; None where it reads anything
        else."""
        if (start := self.starts.get(value.id)) is not None:
            return self._lane(start, lane)
        match self.producer.get(value.id):
            case ops.Const(value=int() as number):
                return number
            case ops.Index(kind=IndexKind.THREAD_RANK):
                return lane
            case ops.Index(kind=IndexKind.THREAD_ID, axis=axis):
                return self._coordinate(lane, list(Axis).index(axis))
            case ops.Index(kind=IndexKind.BLOCK_ID | IndexKind.BLOCK_RANK):
                return 0
            case ops.Cast(x=x):
                return self._lane(x, lane)
            case ops.Binary(op=how, lhs=lhs, rhs=rhs) if how in ARITH:
                left, right = self._lane(lhs, lane), self._lane(rhs, lane)
                if left is None or right is None:
                    return None
                try:
                    return ARITH[how](left, right)
                except ZeroDivisionError:
                    return None
        return None

    def _coordinate(self, lane: int, axis: int) -> int | None:
        """The thread index along `axis` of thread `lane` of a block whose extents are constants, x fastest."""
        extents = [self._lane(extent, 0) for extent in self.block]
        if axis >= len(extents):
            return 0
        below = 1
        for extent in extents[:axis]:
            if extent is None:
                return None
            below *= extent
        here = extents[axis]
        return None if here is None else lane // below % here
