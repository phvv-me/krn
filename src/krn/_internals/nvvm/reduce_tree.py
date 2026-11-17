"""The lane tree of a block reduction, printed in the PINNED order, which the Metal lane tree also computes.

Lane t folds the elements t, t + L, ... of the reduced axis in index order, from the identity of the operation. The
lanes of each warp combine through an xor butterfly with offsets halving from half the warp down to 1, each lane
combining its own value first. The warps combine in warp order through shared memory: lane 0 of each warp stores its
value, and every lane folds the warp values in order. A block under one warp (1, 2, 4, 8 or 16 lanes) is partial, and a
partner at or past
its last lane is skipped rather than combined with an identity. Every lane above the block holds only identities on
the way to lane 0's result, and combining with an identity returns the value exactly, so the skipped combine leaves
the result bit for bit the same. An integer tree sums int32 values, which is exact in any order, so it counts the valid
elements of a reduction the same way."""

from collections.abc import Callable

from krn.compiler.dtypes import F32
from krn.compiler.heuristics import valid_lanes
from krn.compiler.ir import Blocked, Expr, Reduce, Reduction
from krn.compiler.lanes import LayoutKind, lane_map
from krn.errors import TargetError
from krn.frontend.blocks import BLOCK_TEMPLATES, BlockKind

from .dialect import THREADGROUP_SPACE
from .distribute import TREE_DTYPES, Distribution
from .function import Function
from .literal import Literal
from .llvm_type import TARGET

WORD_BYTES = 4  # each shared partial is one 32-bit word
FULL_MASK = "-1"
PARTIAL = "@krn.lane.partial"  # the shared array of one float per warp that a kernel's float lane trees share
PARTIAL_COUNT = "@krn.lane.count"  # the shared array of one int32 per warp that a kernel's integer lane trees share
IDENTITY = {
    Reduction.SUM: -0.0,
    Reduction.PROD: 1.0,
    Reduction.MAX: float("-inf"),
    Reduction.MIN: float("inf"),
}
INTEGER_OPS = (Reduction.SUM,)


class LaneTree:
    """A reduction over the `lanes` threads of one block, as its lane tree. A float tree computes float32 values, and
    the caller widens float16 operands first. An integer tree sums int32 values. A block size outside the lane counts
    the tree holds is refused here. `warp` is the target's reduction warp (`Target.reduction_warp`), the lanes one
    butterfly folds."""

    def __init__(self, lanes: int, warp: int, integer: bool = False) -> None:
        if not valid_lanes(lanes):
            raise TargetError(
                f"a tile reduction over {lanes} threads",
                TARGET,
                f"a lane tree needs a power of two below {warp} threads, or a multiple of {warp}",
                f"launch with a power-of-two block below {warp} threads or a multiple of {warp} threads",
            )
        self.lanes = lanes
        self.warp = warp
        self.shift = warp.bit_length() - 1
        self.butterfly = tuple(warp >> step for step in range(1, warp.bit_length()))
        self.integer = integer
        self.element = "i32" if integer else "float"

    @property
    def warps(self) -> int:
        return -(-self.lanes // self.warp)

    def registers(self, count: int) -> int:
        """The registers a lane folds for `count` elements: lane t holds the elements t, t + lanes, ..."""
        return lane_map(LayoutKind.CYCLIC, (count,), self.lanes).registers

    def reduce(
        self,
        function: Function,
        op: Reduction,
        lane: str,
        value: Callable[[int, str, str], tuple[str, str]],
        count: int,
        partial: str,
    ) -> str:
        """The total of `count` elements over the lanes, which lane t folds as `lane_map` deals them cyclically. The
        callback `value(register, position, inside)` emits one register of this lane: `register` is its index among the
        lane's registers, `position` the i64 index of its element in the reduced elements, and `inside` the i1 that the
        element lies below `count` (`true` when every lane's does). It returns the operand and the i1 that says whether
        it is valid (`true` when it always is). The tree ANDs `inside` into the validity, so `value` must clamp
        `position` to a real element when `inside` is false.
        Every lane runs every register, with no branch around it, so a collective inside `value` is reached by every
        lane. `lane` is the block's i64 thread rank, and `partial` the shared array of one element per warp, named with
        its `@`, that the caller declares with this tree's element type. Returns the total, the same in every lane. Two
        barriers order the partials, so the call must sit in uniform control flow."""
        if self.integer and op not in INTEGER_OPS:
            raise ValueError(f"an integer lane tree sums, not {op}")
        lane32 = function.compute(f"trunc i64 {lane} to i32")
        distribution = Distribution(function, lane, lane_map(LayoutKind.CYCLIC, (count,), self.lanes))
        acc = self._fold(function, op, distribution, value)
        mask, bound = self._shuffle_scope()
        self._butterfly(function, op, acc, lane32, mask, bound)
        return self._gather(function, op, acc, lane32, mask, partial)

    def _butterfly(
        self, function: Function, op: Reduction, acc: str, lane32: str, mask: str, bound: str | None
    ) -> None:
        """Each lane combines its value with its partner's at offsets 16 down to 1. A partner at or past `bound` is no
        lane of the block and keeps the value; a block of whole warps has no such partner."""
        for offset in self.butterfly:
            current = function.load(acc)
            partner = self._shuffle(function, "bfly", mask, current, str(offset))
            combined = self._combine(function, op, current, partner)
            if bound is None:
                function.store(acc, combined)
                continue
            partner_lane = function.compute(f"xor i32 {lane32}, {offset}")
            inside = function.compute(f"icmp ult i32 {partner_lane}, {bound}")
            function.store(
                acc, function.compute(f"select i1 {inside}, {self.element} {combined}, {self.element} {current}")
            )

    def _combine(self, function: Function, op: Reduction, previous: str, value: str) -> str:
        """`previous` then `value`: a sum, a product, or a maximum or minimum that keeps a NaN it already holds, and on
        a tie keeps the value. An integer tree only adds."""
        if self.integer:
            return function.compute(f"add i32 {previous}, {value}")
        match op:
            case Reduction.PROD:
                return function.compute(f"fmul float {previous}, {value}")
            case Reduction.MAX | Reduction.MIN:
                ordered = "ogt" if op is Reduction.MAX else "olt"
                beats = function.compute(f"fcmp {ordered} float {previous}, {value}")
                unordered = function.compute(f"fcmp uno float {previous}, {previous}")
                keep = function.compute(f"or i1 {beats}, {unordered}")
                return function.compute(f"select i1 {keep}, float {previous}, float {value}")
            case _:
                return function.compute(f"fadd float {previous}, {value}")

    def _fold(
        self,
        function: Function,
        op: Reduction,
        distribution: Distribution,
        value: Callable[[int, str, str], tuple[str, str]],
    ) -> str:
        """Each lane folds its own registers in index order into one accumulator slot, starting from the identity. A
        register whose element lies past the reduced elements is folded as invalid, with no branch, so every lane runs
        every register."""
        layout = distribution.layout
        acc = function.generated("lane.acc")
        function.local(acc, self.element)
        function.store(acc, self._identity(op))
        for register in range(layout.registers):
            position = distribution.position(register)
            inside = (
                "true" if layout.full(register) else function.compute(f"icmp ult i64 {position}, {layout.elements}")
            )
            operand, valid = value(register, position, inside)
            self._accumulate(function, op, acc, operand, self._and(function, valid, inside))
        return acc

    def _and(self, function: Function, first: str, second: str) -> str:
        """The i1 that both operands hold, with `true` operands left out."""
        if first == "true":
            return second
        if second == "true":
            return first
        return function.compute(f"and i1 {first}, {second}")

    def _identity(self, op: Reduction) -> str:
        return "0" if self.integer else Literal.of(IDENTITY[op], F32)

    def _accumulate(self, function: Function, op: Reduction, acc: str, operand: str, valid: str) -> None:
        """Folds one element into the accumulator slot when it is valid, and leaves the slot as it is when it is not."""
        current = function.load(acc)
        combined = self._combine(function, op, current, operand)
        if valid == "true":
            function.store(acc, combined)
            return
        function.store(acc, function.compute(f"select i1 {valid}, {self.element} {combined}, {self.element} {current}"))

    def _gather(self, function: Function, op: Reduction, acc: str, lane32: str, mask: str, partial: str) -> str:
        """The warp totals in warp order. A single warp broadcasts lane 0's value; several warps store their totals in
        shared memory, read them after a barrier, and fence the reuse of the partials with a second barrier."""
        if self.warps == 1:
            return self._shuffle(function, "idx", mask, function.load(acc), "0")
        warp = function.compute(f"lshr i32 {lane32}, {self.shift}")
        lane_in_warp = function.compute(f"and i32 {lane32}, {self.warp - 1}")
        leader = function.compute(f"icmp eq i32 {lane_in_warp}, 0")
        taken, merged = function.label("lane.lead"), function.label("lane.merged")
        function.emit(f"br i1 {leader}, label %{taken}, label %{merged}")
        function.open(taken)
        slot = self._slot(function, partial, warp)
        function.emit(f"store {self.element} {function.load(acc)}, {slot}, align 4")
        function.emit(f"br label %{merged}")
        function.open(merged)
        function.barrier()
        total = self._partial(function, partial, 0)
        for index in range(1, self.warps):
            total = self._combine(function, op, total, self._partial(function, partial, index))
        return self._across_barrier(function, total)

    def _across_barrier(self, function: Function, value: str) -> str:
        """The barrier that ends the gather, and `value` after it. A host kernel splits its phases at barriers, so a
        value that crosses one lives in a local slot; the GPU dialects keep it in a register, and their text is
        unchanged."""
        if not function.dialect.shared_arguments:
            function.barrier()
            return value
        slot = function.generated("lane.total")
        function.local(slot, self.element)
        function.store(slot, value)
        function.barrier()
        return function.load(slot)

    def _partial(self, function: Function, partial: str, index: int) -> str:
        slot = self._slot(function, partial, str(index))
        return function.compute(f"load {self.element}, {slot}, align 4")

    def _slot(self, function: Function, partial: str, index: str) -> str:
        """The operand of the shared word at `index`, an i32 operand, of the array `partial`, one word per warp. AIR
        offsets the array's i8 view, which it takes from the global, so the array is one of the module's globals."""
        base = partial
        if function.dialect.typed:
            array = f"[{self.warps} x {self.element}] addrspace({THREADGROUP_SPACE})*"
            base = f"bitcast ({array} {partial} to i8 addrspace({THREADGROUP_SPACE})*)"
        return function.dialect.element_pointer(
            function, THREADGROUP_SPACE, self.element, WORD_BYTES, base, index, "i32"
        )

    def _shuffle(self, function: Function, mode: str, mask: str, value: str, second: str) -> str:
        """A 32-bit shuffle of `value`'s bits: the value of `second`'s lane under the mode. A float travels as its bit
        pattern, an integer as itself."""
        bits = value if self.integer else function.compute(f"bitcast float {value} to i32")
        moved = function.dialect.shuffle(function, mode, mask, bits, second, str(self.warp - 1), uniform=True)
        return moved if self.integer else function.compute(f"bitcast i32 {moved} to float")

    def _shuffle_scope(self) -> tuple[str, str | None]:
        """The member mask of the warp's shuffles and the first lane index past the block. Only a block under one warp
        is partial, so its mask and bound are constants; a block of whole warps has neither."""
        if self.lanes >= self.warp:
            return FULL_MASK, None
        return str((1 << self.lanes) - 1), str(self.lanes)


def on_tree(found: Expr) -> bool:
    """Whether a reduction or block template is computed over a lane tree: a float reduction, a count (an integer tree),
    a shape-keeping block over a float32 operand, and a block template that is arithmetic or has a float operand."""
    match found:
        case Reduce(op=Reduction.COUNT):
            return True
        case Reduce(acc=acc):
            return acc in TREE_DTYPES
        case Blocked(template=template, operand=operand):
            spec = BLOCK_TEMPLATES[template]
            if spec.kind is BlockKind.MAP:
                return False  # its body's reductions fold in index order, not on the lane tree
            if spec.kind is BlockKind.KEEP:
                return operand.dtype == F32
            return spec.arithmetic or operand.dtype in TREE_DTYPES
    return False
