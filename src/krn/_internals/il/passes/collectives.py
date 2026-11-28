"""The collectives pass: a block-scope reduction, scan or vote becomes group operations, shared slots and barriers.

A portable kernel may say `reduce(op, x, scope=block)`, `scan(...)` or `vote(...)`: what every thread of the block
takes part in. The planned stage has group scope only (the lanes of one warp or SIMD-group), so this pass writes the
cross-group part out, in the order today's printer fixes (`nvvm/reduce_tree.py`, `frontend/groups/cg.py`):

- a reduction folds each segment of `tree_width` lanes by one group reduce, and the segment totals in segment order
  through one shared slot a segment, with two barriers (the second fences the slots' reuse). Lane trees pin the order,
  so a block under one segment is a segment of its own width, and its total is broadcast from lane 0 so every lane
  holds one value (the sign of a zero of a maximum may differ between the lanes of a butterfly).
- a scan scans each group, shares the group totals, and each later group adds the totals before it as a carry.
- a vote counts the predicate in each group, shares the counts, and sums them in group order.

Group-scope operations pass through unchanged: the legal stage spells them (`nv.redux_sync`, `apple.simd_sum`, or the
shuffle butterfly of `combine` below). `combine` and `identity` are the one definition of what an operator means, for
this pass and for the legal rows that expand a group reduce or scan into shuffles.

The pass keeps the kernel's stage: it removes the block-scope collectives, and `verify.planned` is the check.
"""

from collections.abc import Callable
from dataclasses import replace
from math import inf

from krn._internals.dataclass import node, value
from krn.compiler.contract import ReductionOrder
from krn.compiler.dtypes import F32, I32, I64, U1, U32, Dtype, Kind
from krn.compiler.ir import Fn
from krn.compiler.ir import Op as Arith
from krn.errors import Span
from krn.facts.targets import REDUCTION_WARP, Target

from ..builder import Builder, Rewriter
from ..context import Context, Pass, Refusal
from ..ops import (
    AllocShared,
    Ballot,
    BarrierScope,
    CollectiveScope,
    CombineOp,
    Const,
    FoldKind,
    For,
    If,
    IndexKind,
    Op,
    Reduce,
    Scan,
    ShuffleMode,
    Vote,
    VoteKind,
    While,
)
from ..regions import Decision, Kernel, Region
from ..size import SizeClass, chunk_count, group_lanes
from ..size import size_class as size_class_of
from ..types import INDEX, Level, PtrType, Space, Type, element
from ..values import Provenance, Value
from ..verify import divergent_values

__all__ = [
    "CollectivesPass",
    "Machine",
    "RowScan",
    "SizeClass",
    "accumulator",
    "combine",
    "grid_blocks",
    "identity",
    "lanes",
    "merge",
    "moments_join",
    "neutral",
    "scan_rows",
    "size_class",
    "softmax_join",
]

BARRIER_LEVELS = frozenset(
    {Level.BLOCK, Level.GROUP, Level.ELEMENTS}
)  # the loops whose threads reach a barrier unevenly
PINNED = (("order", "pinned"),)  # the attribute of a group operation whose order a lane tree fixes
BITWISE = frozenset({CombineOp.AND, CombineOp.OR, CombineOp.XOR})
ON_BOOLEANS = {CombineOp.AND: Arith.LAND, CombineOp.OR: Arith.LOR, CombineOp.XOR: Arith.NE}
ARITHMETIC = {
    CombineOp.ADD: Arith.ADD,
    CombineOp.COUNT: Arith.ADD,  # the counts of two pieces of a row add
    CombineOp.MUL: Arith.MUL,
    CombineOp.AND: Arith.AND,
    CombineOp.OR: Arith.OR,
    CombineOp.XOR: Arith.XOR,
}


def accumulator(dtype: Dtype, op: CombineOp) -> Dtype:
    """The dtype a fold of `dtype` accumulates in: float32 for a float of 32 bits or fewer under a sum or a product,
    whose result is rounded to `dtype` once at the end, and `dtype` itself otherwise (a maximum, a minimum and an
    integer fold are exact; a count is an i32 whatever it counts). Whoever stages, publishes or scans a value of a
    declared reduction or scan folds in it."""
    if op is CombineOp.COUNT:
        return I32
    return F32 if dtype.is_float and dtype.bits <= 32 and op in (CombineOp.ADD, CombineOp.MUL) else dtype


def combine(b: Builder, op: CombineOp, previous: Value, value: Value) -> Value:
    """`previous` then `value` under `op`, as the lane tree combines them. A maximum or minimum keeps a NaN it already
    holds and, on a tie, takes `value`, so the operands do not commute: a lane's own value is `previous`."""
    dtype = element(previous.type)
    match op:
        case CombineOp.MAX | CombineOp.MIN:
            beats = b.binary(Arith.GT if op is CombineOp.MAX else Arith.LT, previous, value)
            if dtype.is_float:
                held = b.binary(Arith.NE, previous, previous)  # a NaN differs from itself
                beats = b.binary(Arith.LOR, beats, held)
            return b.select(beats, previous, value)
        case _ if dtype == U1 and op in ON_BOOLEANS:
            return b.binary(ON_BOOLEANS[op], previous, value)
        case _ if dtype.is_float and op in BITWISE:
            raise Refusal(
                f"{op} reduction",
                f"{op} combines bits, and {dtype} is a float: convert the operand to an integer first",
            )
        case _:
            return b.binary(ARITHMETIC[op], previous, value)


def identity(b: Builder, op: CombineOp, dtype: Dtype) -> Value:
    """The value that leaves any other unchanged under `op`. A float sum starts from -0.0, which `x + -0.0` leaves
    exactly, as the lane tree does."""
    return b.const(_identity(op, dtype), dtype)


def _identity(op: CombineOp, dtype: Dtype) -> bool | int | float:
    match op:
        case CombineOp.ADD:
            return -0.0 if dtype.is_float else 0
        case CombineOp.COUNT:
            return 0
        case CombineOp.MUL:
            return 1
        case CombineOp.MAX:
            return -inf if dtype.is_float else _lowest(dtype)
        case CombineOp.MIN:
            return inf if dtype.is_float else _highest(dtype)
        case CombineOp.AND:
            return True if dtype == U1 else _highest(dtype) if dtype.kind is Kind.UINT else -1
        case CombineOp.OR | CombineOp.XOR:
            return False if dtype == U1 else 0


def _lowest(dtype: Dtype) -> int:
    return -(1 << (dtype.bits - 1)) if dtype.kind is Kind.SINT else 0


def _highest(dtype: Dtype) -> int:
    return (1 << (dtype.bits - 1)) - 1 if dtype.kind is Kind.SINT else (1 << dtype.bits) - 1


def merge(b: Builder, kind: FoldKind, left: tuple[Value, ...], right: tuple[Value, ...]) -> tuple[Value, ...]:
    """The state `left`, then the state `right`, under `kind`: the one definition of every statistic's combine, for this
    pass's block expansion, for the chunks' partials and for the legal rows that spell a group tree by shuffles. `left`
    is the earlier piece (a lane's own state, or the total so far) and `right` the later one (a partner's, or the next
    slot); each holds `kind.inputs` values, in the order of the kind: one for a scalar kind, (peak, total) for SOFTMAX,
    (count, mean, m2) for MOMENTS, (value, index) for ARGMAX and ARGMIN. The result holds the same number."""
    match kind:
        case FoldKind.SOFTMAX:
            return softmax_join(b, left, right)
        case FoldKind.MOMENTS:
            return moments_join(b, left, right)
        case FoldKind.ARGMAX | FoldKind.ARGMIN:
            return _arg_join(b, kind is FoldKind.ARGMAX, left, right)
        case _:
            return (combine(b, CombineOp(kind.value), left[0], right[0]),)


def neutral(b: Builder, kind: FoldKind, dtype: Dtype) -> tuple[Value, ...]:
    """The state that leaves any other unchanged under `kind` over `dtype`: the identity of a scalar kind, (-inf, 0) for
    SOFTMAX, (0, 0, 0) for MOMENTS, and for ARGMAX and ARGMIN the worst value with the largest index, so that a real
    element wins every tie against it."""
    match kind:
        case FoldKind.SOFTMAX:
            return b.const(-inf, dtype), b.const(0.0, dtype)
        case FoldKind.MOMENTS:
            return tuple(b.const(0.0, dtype) for _ in range(3))
        case FoldKind.ARGMAX | FoldKind.ARGMIN:
            worst = -inf if kind is FoldKind.ARGMAX else inf
            return b.const(worst, dtype), b.const(_highest(I64), I64)
        case _:
            return (identity(b, CombineOp(kind.value), dtype),)


def softmax_join(b: Builder, left: tuple[Value, ...], right: tuple[Value, ...]) -> tuple[Value, ...]:
    """Two (peak, total) pieces as one: the larger peak, and each total rescaled to it. A piece whose peak is the larger
    keeps its total as it is, so two empty pieces (peak minus infinity) join as an empty piece, not as NaN."""
    (peak, total), (other, rest) = left, right
    top = combine(b, CombineOp.MAX, peak, other)
    zero = b.const(0.0, element(top.type))
    return top, b.add(b.mul(total, _weight(b, peak, top, zero)), b.mul(rest, _weight(b, other, top, zero)))


def _weight(b: Builder, held: Value, top: Value, zero: Value) -> Value:
    """exp(held - top) with the shift taken as exactly zero where the two are equal, which an empty piece (minus
    infinity on both sides) would turn into NaN."""
    return b.math(Fn.EXP, b.select(b.binary(Arith.EQ, held, top), zero, b.sub(held, top)))


def moments_join(b: Builder, left: tuple[Value, ...], right: tuple[Value, ...]) -> tuple[Value, ...]:
    """Two (count, mean, m2) pieces as one by Chan's update: with delta the difference of the means, the mean moves by
    delta * n' / (n + n') and the m2 gains delta ** 2 * n * n' / (n + n'). Two empty pieces join as an empty piece."""
    (count, mean, spread), (other, shifted, rest) = left, right
    total = b.add(count, other)
    share = b.div(other, combine(b, CombineOp.MAX, total, b.const(1.0, element(total.type))))
    delta = b.sub(shifted, mean)
    return (
        total,
        b.add(mean, b.mul(delta, share)),
        b.add(b.add(spread, rest), b.mul(b.mul(delta, delta), b.mul(count, share))),
    )


def _arg_join(b: Builder, largest: bool, left: tuple[Value, ...], right: tuple[Value, ...]) -> tuple[Value, ...]:
    """Two (value, index) pieces as one, the way torch picks an argmax or argmin: the right piece takes over when its
    value is strictly better, or equal with the smaller index; a NaN beats every number, and of two NaNs the smaller
    index wins. A NaN differs from itself, which is how it is found."""
    (value_, index), (other, later) = left, right
    nan, other_nan = b.binary(Arith.NE, value_, value_), b.binary(Arith.NE, other, other)
    beats = b.binary(Arith.GT if largest else Arith.LT, other, value_)
    tie = b.binary(Arith.LAND, b.binary(Arith.EQ, other, value_), b.binary(Arith.LT, later, index))
    both = b.binary(Arith.LAND, b.binary(Arith.LAND, nan, other_nan), b.binary(Arith.LT, later, index))
    cleanly = b.binary(
        Arith.LAND,
        b.binary(Arith.LAND, b.unary(Arith.NOT, nan), b.unary(Arith.NOT, other_nan)),
        b.binary(Arith.LOR, beats, tie),
    )
    lone = b.binary(Arith.LAND, b.unary(Arith.NOT, nan), other_nan)
    take = b.binary(Arith.LOR, b.binary(Arith.LOR, lone, cleanly), both)
    return b.select(take, other, value_), b.select(take, later, index)


@value
class Machine:
    """What a block collective reads: the threads of the block, the lanes of one hardware group (`group_width`, which
    scans and votes use), the lanes of the reduction's group (`reduction_width`, at most 32 on every target: a wave of
    64 reduces as two logical warps), and the order the kernel's contract asks for."""

    arch: str
    threads: int
    group_width: int
    reduction_width: int
    order: ReductionOrder
    rows: int = 1  # the blocks of the launch, which the chunks of a long row share the resident blocks with
    resident: int = 0  # the blocks one launch may hold at once; 0 where chunking buys nothing

    @classmethod
    def of(cls, target: Target, threads: int, order: ReductionOrder, rows: int = 1) -> Machine:
        return cls(
            arch=target.arch,
            threads=threads,
            group_width=target.warp_size,
            reduction_width=target.reduction_warp,
            order=order,
            rows=rows,
            resident=target.resident_blocks,
        )

    @property
    def groups(self) -> int:
        return -(-self.threads // self.group_width)

    def tree(self, what: str, span: Span | None) -> int:
        """The lanes of one segment of a lane tree over this block: the reduction width, or the threads of a block under
        one segment. Any other size leaves a segment part way populated, and is refused."""
        width, threads = self.reduction_width, self.threads
        if threads >= width and threads % width == 0:
            tree = width
        elif 0 < threads < width and threads & (threads - 1) == 0:
            tree = threads
        else:
            raise Refusal(
                what,
                f"a lane tree over {threads} threads on {self.arch} needs a power of two below {width} threads or a "
                f"multiple of {width}. Instead: launch a block of such a size",
                span,
            )
        if self.group_width == 1 and self.order is not ReductionOrder.ROUTINE:
            raise Refusal(
                what,
                f"{self.arch} has one-lane groups, so the {self.order} order of the kernel's contract has no lane tree "
                "to fold in. Instead: request reproducibility=native, or launch on a target with 32-lane groups",
                span,
            )
        return tree

    def segments(self, tree: int) -> int:
        return -(-self.threads // tree)

    def chunks(self, elements: int) -> int:
        """The chunks a row of `elements` is cut into (`size.chunk_count`): 1 means the row stays one block."""
        return chunk_count(elements, self.threads, self.rows, self.resident)

    def size_class(self, elements: int) -> SizeClass:
        """The class of a region over `elements` of one row (`size.size_class`)."""
        return size_class_of(elements, self.group_width, self.threads, self.rows, self.resident)

    def lanes(self, size: SizeClass) -> int:
        """The lanes that hold a region of this class: one, a group (or the block, when narrower), or the block."""
        group = group_lanes(self.group_width, self.threads)
        return {SizeClass.THREAD: 1, SizeClass.GROUP: group}.get(size, self.threads)


def size_class(elements: int, machine: Machine) -> SizeClass:
    return machine.size_class(elements)


def lanes(size: SizeClass, machine: Machine) -> int:
    return machine.lanes(size)


def grid_blocks(kernel: Kernel) -> int:
    """The blocks of the launch when its grid extents are constants, else 1: what a long row shares the device with."""
    constants = {r: op.value for op in kernel.body.ops if isinstance(op, Const) for r in op.results}
    blocks = 1
    for extent in kernel.launch.grid:
        number = constants.get(extent)
        blocks *= number if isinstance(number, int) and not isinstance(number, bool) else 1
    return blocks


type Spells = Callable[[Op], bool]  # whether the target's legal stage spells an operation in one instruction


def spells_nothing(op: Op) -> bool:
    return False


class CollectivesPass(Pass):
    """Lowers every block-scope reduction, scan and vote of a portable kernel to group-scope operations, except a
    block vote the target spells in one instruction (a barrier that counts its threads' predicates), which stays one
    planned operation: a collective with a legal row is never expanded. `spells` is the capability query, built from
    the legal table of the target by the integrator (`lambda op: table.resolve(op, site) is not None`), so this pass
    names no vendor and does not import the legal stage; the default spells nothing."""

    def __init__(self, spells: Spells = spells_nothing) -> None:
        self.spells = spells

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        order = kernel.contract.reduction_order if kernel.contract is not None else ReductionOrder.ROUTINE
        machine = Machine.of(context.target, context.threads, order, grid_blocks(kernel))
        return _Lowering(machine, self.spells).run(kernel)


class _Lowering(Rewriter):
    """The rewrite. The shared slots and the constants it needs stand at the top of the kernel's body, since shared
    memory is allocated there, and every use below them is dominated by them."""

    def __init__(self, machine: Machine, spells: Spells) -> None:
        self.machine = machine
        self.spells = spells
        self.hoisted: list[Op] = []
        self.decisions: list[Decision] = []
        self._constants: dict[tuple[bool | int | float, Type, Provenance], Value] = {}
        self._slots: dict[Dtype, Value] = {}
        self._levels: list[Level] = []
        self._guards: list[tuple[Value, ...]] = []  # the conditions and loop bounds around the operation being visited
        self._divergent: frozenset[Value] = frozenset()

    def run(self, kernel: Kernel) -> Kernel:
        self._divergent = divergent_values(kernel.body, (), block=True, workspaces=[w.ptr for w in kernel.workspaces])
        lowered = super().run(kernel)
        if not self.decisions:
            return kernel
        body = Region(lowered.body.args, (*self.hoisted, *lowered.body.ops))
        return replace(lowered, body=body, decisions=(*lowered.decisions, *self.decisions))

    def visit_For(self, op: For) -> None:
        self._levels.append(op.level)
        self._guards.append((op.start, op.stop, op.step))
        self.copy(op)
        self._guards.pop()
        self._levels.pop()

    def visit_If(self, op: If) -> None:
        self._guards.append((op.cond,))
        self.copy(op)
        self._guards.pop()

    def visit_While(self, op: While) -> None:
        self._guards.append(op.inits)  # a loop whose trip count the threads may disagree on is read as divergent
        self.copy(op)
        self._guards.pop()

    def visit_Reduce(self, op: Reduce) -> None:
        if op.scope is not CollectiveScope.BLOCK:
            return self.copy(op)
        if len(op.xs) != 1 or (combining := op.kinds[0].combine) is None:
            raise Refusal(
                f"reduce {[str(k) for k in op.kinds]} (scope block)",
                "the block expansion of a tuple or pair reduce is not built yet: reduce each value alone",
                op.span,
            )
        what = f"reduce {combining} (scope block)"
        self._admit(what, op)
        if self._whole(op, what):
            return self.copy(op)
        tree = self.machine.tree(what, op.span)
        segments = self.machine.segments(tree)
        how = "then lane 0 to every lane" if segments == 1 else "one shared slot a segment, two barriers"
        self._decide(op, what, f"{segments} segments of {tree} lanes: a group reduce, {how}")
        with self.builder.at(op.span):
            self.bind(op.results[0], self._reduce(combining, self.lookup(op.xs[0]), tree))

    def visit_Scan(self, op: Scan) -> None:
        if op.scope is not CollectiveScope.BLOCK:
            return self.copy(op)
        what = f"scan {op.op} (scope block)"
        self._admit(what, op)
        if self._whole(op, what):
            return self.copy(op)
        if op.width is not None:
            raise Refusal(what, "a block scan has no width: its groups are the target's own", op.span)
        groups = self.machine.groups
        how = (
            "a group scan" if groups == 1 else f"a group scan, {groups} group totals through shared slots, two barriers"
        )
        self._decide(op, what, f"{self.machine.threads} threads in groups of {self.machine.group_width}: {how}")
        with self.builder.at(op.span):
            self.bind(op.results[0], self._scan(op, self.lookup(op.x)))

    def visit_Vote(self, op: Vote) -> None:
        if op.scope is not CollectiveScope.BLOCK:
            return self.copy(op)
        what = f"vote {op.kind} (scope block)"
        self._admit(what, op)
        if self._whole(op, what):
            return self.copy(op)
        groups = self.machine.groups
        how = "a group count" if groups == 1 else f"a group count, {groups} counts through shared slots, two barriers"
        self._decide(op, what, f"{self.machine.threads} threads in groups of {self.machine.group_width}: {how}")
        with self.builder.at(op.span):
            self.bind(op.results[0], self._vote(op.kind, self.lookup(op.pred)))

    def visit_Ballot(self, op: Ballot) -> None:
        if op.scope is CollectiveScope.BLOCK:
            raise Refusal(
                "ballot (scope block)",
                "a ballot is one bit a lane in one mask word, and a block holds more lanes than a word. "
                "Instead: ballot inside a group, or count the predicate with a vote",
                op.span,
            )
        self.copy(op)

    def _admit(self, what: str, op: Op) -> None:
        """Every thread of the block must reach the barriers an expansion places, so no loop of the threads' own counts
        and no condition or bound that differs between threads may surround it."""
        if hit := next((level for level in self._levels if level in BARRIER_LEVELS), None):
            raise Refusal(
                what,
                f"it sits in a loop of level {hit}, where the threads run a different number of times, so the barrier "
                "of its expansion is not reached by all of them. Instead: hoist it out, or loop at serial level",
                op.span,
            )
        if bad := next((v for guard in self._guards for v in guard if v in self._divergent), None):
            raise Refusal(
                what,
                f"it sits under a condition or loop bound ({bad}) that may differ between the threads of the block, "
                "so the barriers of its expansion are not reached by all of them. Instead: branch on a value every "
                "thread computes alike",
                op.span,
            )

    def _whole(self, op: Op, what: str) -> bool:
        """Whether the target spells this block collective in one instruction, so it stays one planned operation."""
        if not self.spells(op):
            return False
        self._decide(op, what, "kept whole: the target spells it in one instruction")
        return True

    def _decide(self, op: Op, what: str, why: str) -> None:
        self.decisions.append(Decision("collectives", what, f"size class {SizeClass.BLOCK}: {why}", op.span))

    # reduce

    def _reduce(self, op: CombineOp, x: Value, tree: int) -> Value:
        """The block's total of `x` in every thread: each segment reduces, and the totals fold in segment order."""
        b, m = self.builder, self.machine
        partial = self._pinned(Reduce.of(op, x, CollectiveScope.GROUP, tree), x, "partial")
        segments = m.segments(tree)
        if segments == 1:
            return b.shuffle(ShuffleMode.IDX, partial, self._index(0), tree, name="total")
        slots = self._slot(element(x.type))
        segment, lane = self._segment(tree)
        self._publish(slots, segment, self._is(lane, 0), partial)
        total = self._fold(slots, op, self._index(segments))
        b.barrier(BarrierScope.BLOCK)
        return total

    def _pinned(self, op: Reduce | Scan, x: Value, name: str) -> Value:
        """The group operation of a lane tree: its order is pinned on every target, which the attribute tells the legal
        rows, so none of them takes the hardware's own order for it."""
        result = self.builder.value(x.type, name)
        self.builder.emit(replace(op, results=(result,), attrs=PINNED))
        return result

    def _publish(self, slots: Value, at: Value, leader: Value, value: Value) -> None:
        """One lane a segment stores its value, and the block's barrier makes the slots visible."""
        b = self.builder
        with b.if_(leader) as lead, lead.then():
            b.store(slots, at, value)
        b.barrier(BarrierScope.BLOCK)

    def _fold(self, slots: Value, op: CombineOp, stop: Value) -> Value:
        """`slots[0]` combined with `slots[1]` to `slots[stop - 1]`, in that order."""
        b = self.builder
        first = b.load(slots, self._index(0))
        with b.for_(Level.SERIAL, self._index(1), stop, self._index(1), inits=(first,), name="slot") as loop:
            loop.yield_(combine(b, op, loop.carried[0], b.load(slots, loop.index)))
        return loop.results[0]

    # scan

    def _scan(self, op: Scan, x: Value) -> Value:
        """Each group scans, the last lane of each group shares the group total, and each later group takes the total of
        the groups before it as its carry, folded in group order."""
        b, m = self.builder, self.machine
        dtype, width = element(x.type), m.group_width
        group, lane = b.index(IndexKind.GROUP_ID, name="group"), b.index(IndexKind.LANE_ID, name="lane")
        inclusive = self._pinned(Scan(op.op, x, CollectiveScope.GROUP, width=width), x, "inclusive")
        mine = inclusive
        if op.exclusive:
            behind = b.shuffle(ShuffleMode.UP, inclusive, self._index(1), width, name="behind")
            mine = b.select(self._is(lane, 0), self._neutral(op, dtype), behind)
        if m.groups == 1:
            return mine
        slots = self._slot(dtype)
        self._publish(slots, group, self._is(lane, width - 1), inclusive)
        with b.if_(b.binary(Arith.GT, group, self._index(0)), (x.type,)) as branch:
            with branch.then():
                carry = self._fold(slots, op.op, group)
                joined = combine(b, op.op, carry, mine)
                branch.yield_(b.select(self._is(lane, 0), carry, joined) if op.exclusive else joined)
            with branch.orelse():
                branch.yield_(mine)
        b.barrier(BarrierScope.BLOCK)
        return branch.results[0]

    def _neutral(self, op: Scan, dtype: Dtype) -> Value:
        """What lane 0 of an exclusive scan takes: the scan's own identity, else the operator's."""
        return self.lookup(op.identity) if op.identity is not None else identity(self.builder, op.op, dtype)

    # vote

    def _vote(self, kind: VoteKind, pred: Value) -> Value:
        """The block's count of true predicates: each group counts, shares, and every thread sums the counts in group
        order. `all` is a count of every thread, `any` a nonzero count, `eq` a count of none or of every thread."""
        b, m = self.builder, self.machine
        total = counted = b.vote(VoteKind.COUNT, pred, CollectiveScope.GROUP, name="counted")
        if m.groups > 1:
            slots = self._slot(U32)
            group, lane = b.index(IndexKind.GROUP_ID, name="group"), b.index(IndexKind.LANE_ID, name="lane")
            self._publish(slots, group, self._is(lane, 0), counted)
            total = self._fold(slots, CombineOp.ADD, self._index(m.groups))
            b.barrier(BarrierScope.BLOCK)
        everyone = self._constant(m.threads, U32, Provenance.derived("threads"), "threads")
        none = self._constant(0, U32, Provenance.literal(), None)
        match kind:
            case VoteKind.COUNT:
                return total
            case VoteKind.ALL:
                return b.binary(Arith.EQ, total, everyone, name="all")
            case VoteKind.ANY:
                return b.binary(Arith.NE, total, none, name="any")
            case VoteKind.EQ:
                return b.binary(
                    Arith.LOR, b.binary(Arith.EQ, total, none), b.binary(Arith.EQ, total, everyone), name="uniform"
                )

    # shared slots, lanes and constants

    def _slot(self, dtype: Dtype) -> Value:
        """The block-shared array of one `dtype` a group, shared by every expansion of that dtype (the second barrier of
        each fences the next one's stores)."""
        if dtype not in self._slots:
            count = max(self.machine.groups, -(-self.machine.threads // self.machine.reduction_width))
            slots = self.builder.value(PtrType(Space.SHARED, dtype), f"slots_{dtype}")
            self.hoisted.append(AllocShared(dtype, count, results=(slots,)))
            self._slots[dtype] = slots
        return self._slots[dtype]

    def _segment(self, tree: int) -> tuple[Value, Value]:
        """The segment of `tree` lanes this thread is in, and its lane inside it."""
        b, m = self.builder, self.machine
        if tree == m.group_width:
            return b.index(IndexKind.GROUP_ID, name="segment"), b.index(IndexKind.LANE_ID, name="lane")
        rank = b.index(IndexKind.THREAD_RANK, name="rank")
        width = self._constant(tree, INDEX, Provenance.target("reduction_width"), "reduction_width")
        return b.div(rank, width, name="segment"), b.mod(rank, width, name="lane")

    def _is(self, lane: Value, number: int) -> Value:
        return self.builder.binary(Arith.EQ, lane, self._index(number))

    def _index(self, number: int) -> Value:
        return self._constant(number, INDEX, Provenance.literal(), None)

    def _constant(self, number: bool | int | float, type_: Type, provenance: Provenance, name: str | None) -> Value:
        """A constant at the top of the body, reused wherever the same one is read."""
        key = (number, type_, provenance)
        if key not in self._constants:
            constant = self.builder.value(type_, name)
            self.hoisted.append(Const(number, provenance, results=(constant,)))
            self._constants[key] = constant
        return self._constants[key]


@node
class _Row:
    """One row a lane works on: where the row starts in the buffer, the lane's place in it, and the direction."""

    base: Value
    lane: Value
    reverse: bool


class RowScan:
    """Scans each row of a row-major shared buffer in place, along the row: the lowering of a declared `Tile` scan of
    any length on any target, which `tiles` calls once it has staged the operand in `buffer` (with the barrier before
    and after).

    A row is shared by `lanes` lanes: one group each when the rows fill the groups of the block (a group scan, no
    barrier), else the whole block (the block scan). Each lane scans its `per_lane` consecutive elements serially, in
    registers, with the tail masked by the row's length, the lanes' totals join by an exclusive scan, and each lane adds
    its carry back, so a row of 1000 is as good as one of 1024. The order is fixed by the layout (a lane's elements,
    then the lanes in order), and a reverse scan reads the row from its last element by a mirrored index and nothing
    else. An exclusive scan starts each row from `neutral`.

    A row held by one thread (a one-lane group, the CPU) is split into `REDUCTION_WARP` virtual lanes, the number the
    group scan has everywhere else: each scans its run serially, the lane totals are scanned in the group scan's own
    association (Hillis-Steele, offsets 1, 2, 4 ... over a per-thread array), and each lane takes the carry of those
    before it. The rounding then follows the same order and the same error profile on every target, and a serial
    scan of a whole long row, whose error grows with its length, is never taken."""

    def __init__(self, builder: Builder, machine: Machine, op: CombineOp, buffer: Value, rows: int, cols: int) -> None:
        self.b = builder
        self.op = op
        self.buffer = buffer
        self.rows = rows
        self.cols = cols
        self.dtype = element(buffer.type)
        width, threads = machine.group_width, machine.threads
        groups = threads // width if width > 1 and threads % width == 0 else 0
        self.by_group = groups > 0 and rows >= groups
        self.lanes = width if self.by_group else threads
        self.rows_at_once = groups if self.by_group else 1
        self.virtual = REDUCTION_WARP if self.lanes == 1 else 0  # the lanes a one-thread row is split into
        self.per_lane = -(-cols // (self.virtual or self.lanes))

    def run(self, *, exclusive: bool = False, reverse: bool = False, neutral: Value | None = None) -> None:
        b = self.b
        seed = neutral if neutral is not None else identity(b, self.op, self.dtype)
        lane = b.index(IndexKind.LANE_ID if self.by_group else IndexKind.THREAD_RANK, name="lane")
        first = b.index(IndexKind.GROUP_ID, name="group") if self.by_group else b.const(0, INDEX)
        step = b.const(self.rows_at_once, INDEX)
        with b.for_(Level.SERIAL, first, b.const(self.rows, INDEX), step, name="row") as rows:
            base = b.mul(rows.index, b.const(self.cols, INDEX))
            if self.virtual:
                self._virtually(base, seed, exclusive, reverse)
            else:
                row = _Row(base, lane, reverse)
                total = self._local(row, seed)
                self._apply(row, self._carry(total, seed), seed, exclusive)

    def _virtually(self, base: Value, seed: Value, exclusive: bool, reverse: bool) -> None:
        """One thread's row as `virtual` lanes: each scans its run, the totals scan as a group's lanes would, and each
        run takes the carry of the totals before it."""
        b, lanes = self.b, self.virtual
        totals = b.alloc_local(self.dtype, lanes, name="totals")
        with b.for_(Level.SERIAL, b.const(0, INDEX), b.const(lanes, INDEX), name="virtual") as each:
            b.store(totals, each.index, self._local(_Row(base, each.index, reverse), seed))
        offset = 1
        while offset < lanes:  # Hillis-Steele, highest lane first so the lanes below still hold the old totals
            with b.for_(Level.SERIAL, b.const(0, INDEX), b.const(lanes - offset, INDEX), name="step") as step:
                lane = b.sub(b.const(lanes - 1, INDEX), step.index)
                joined = combine(b, self.op, b.load(totals, b.sub(lane, b.const(offset, INDEX))), b.load(totals, lane))
                b.store(totals, lane, joined)
            offset *= 2
        with b.for_(Level.SERIAL, b.const(0, INDEX), b.const(lanes, INDEX), name="virtual") as each:
            first = b.eq(each.index, b.const(0, INDEX))
            before = b.select(first, b.const(0, INDEX), b.sub(each.index, b.const(1, INDEX)))
            carry = b.select(first, seed, b.load(totals, before))
            self._apply(_Row(base, each.index, reverse), carry, seed, exclusive)

    def _where(self, row: _Row, k: Value) -> tuple[Value, Value]:
        """The element `k` of this lane's run: whether it lies inside the row, and where it is in the buffer."""
        b = self.b
        at = b.add(b.mul(row.lane, b.const(self.per_lane, INDEX)), k)  # its place along the row
        inside = b.lt(at, b.const(self.cols, INDEX))
        along = b.sub(b.const(self.cols - 1, INDEX), at) if row.reverse else at
        return inside, b.add(row.base, along)

    def _local(self, row: _Row, seed: Value) -> Value:
        """Each lane scans its run in place, and its last value is the lane's total."""
        b = self.b
        with b.for_(Level.SERIAL, b.const(0, INDEX), b.const(self.per_lane, INDEX), inits=(seed,), name="k") as loop:
            inside, at = self._where(row, loop.index)
            with b.if_(inside, (self.dtype,)) as branch:
                with branch.then():
                    scanned = combine(b, self.op, loop.carried[0], b.load(self.buffer, at))
                    b.store(self.buffer, at, scanned)
                    branch.yield_(scanned)
                with branch.orelse():
                    branch.yield_(loop.carried[0])
            loop.yield_(branch.results[0])
        return loop.results[0]

    def _carry(self, total: Value, seed: Value) -> Value:
        """The combined totals of the lanes before this one: an exclusive scan over the lanes of the row."""
        scope = CollectiveScope.GROUP if self.by_group else CollectiveScope.BLOCK
        width = self.lanes if self.by_group else None
        return self.b.scan(self.op, total, scope, exclusive=True, identity=seed, width=width, name="carry")

    def _apply(self, row: _Row, carry: Value, seed: Value, exclusive: bool) -> None:
        """Each lane adds its carry to its run: an inclusive result is the carry then the element's local scan, an
        exclusive one the carry then the local scan of the element before."""
        b = self.b
        with b.for_(Level.SERIAL, b.const(0, INDEX), b.const(self.per_lane, INDEX), inits=(seed,), name="k") as loop:
            inside, at = self._where(row, loop.index)
            with b.if_(inside, (self.dtype,)) as branch:
                with branch.then():
                    local = b.load(self.buffer, at)
                    b.store(self.buffer, at, combine(b, self.op, carry, loop.carried[0] if exclusive else local))
                    branch.yield_(local)
                with branch.orelse():
                    branch.yield_(loop.carried[0])
            loop.yield_(branch.results[0])


def scan_rows(
    builder: Builder,
    machine: Machine,
    op: CombineOp,
    buffer: Value,
    rows: int,
    cols: int,
    *,
    exclusive: bool = False,
    reverse: bool = False,
    neutral: Value | None = None,
) -> None:
    """Scans `rows` rows of `cols` elements of the shared `buffer` in place (see `RowScan`). The caller places the
    barriers that publish the staged operand and the result."""
    RowScan(builder, machine, op, buffer, rows, cols).run(exclusive=exclusive, reverse=reverse, neutral=neutral)
