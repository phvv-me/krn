"""The numbers each integer of a kernel can hold.

They start at the constants and at what the launch promises: a narrow tensor has fewer than `NARROW_ELEMENTS` elements,
and the launch at most `Context.most_threads` threads. From there they go through arithmetic, branches and loops."""

import re
from collections.abc import Iterator, Sequence
from functools import partial
from itertools import chain, product

from ....compiler.dtypes import I64, PY_INT, Dtype, Kind
from ....compiler.ir import Fn
from ....compiler.ir import Op as Arith
from ....layout import NARROW_ELEMENTS
from ..context import Context
from ..ops import Binary, Cast, Condition, Const, For, If, Index, IndexKind, Math, Op, Select, Unary, While, Yield
from ..regions import Kernel, Region
from ..types import element, is_integral
from ..values import Value

type Range = tuple[int, int]
"""The least and the largest number a value holds."""
type Factors = tuple[str, frozenset[str]]
"""Extents of one tensor, or of the grid, that a value is the product of: the tensor's name and the extents'."""

EXTENT = re.compile(r"n\d+")
"""What follows a tensor's name in the slot of an extent (`x_n0`)."""
LEVELS = (-(2**63), -(2**32), -(2**31), -1, 0, 2**31 - 1, 2**32 - 1, 2**63 - 1, 2**64 - 1)
"""Where the bounds of a carried value stop on their way up, so that a loop settles in a few trips."""
SWAPPED = {Arith.GT: Arith.LT, Arith.GE: Arith.LE}
OPPOSITE = {Arith.LT: Arith.GE, Arith.LE: Arith.GT, Arith.GT: Arith.LE, Arith.GE: Arith.LT}
GRID = "grid"
PRODUCTS = (Arith.MUL, Arith.WMUL)


class Ranges:
    """The range of every integer value of one kernel. `ranges[value]` is its type's own where nothing narrows it."""

    def __init__(self, kernel: Kernel, context: Context) -> None:
        self.context = context
        self.blocks = context.most_threads // context.threads
        self.factors: dict[Value, Factors] = {}
        self.known: dict[Value, Range] = {}
        self.tests: dict[Value, Binary] = {}
        self._parameters(kernel)
        self._follow(kernel.body)

    def __getitem__(self, value: Value) -> Range:
        return self.known.get(value) or bounds(element(value.type))

    def fits(self, dtype: Dtype, *values: Value) -> bool:
        """Whether every number the values hold is one of `dtype`."""
        return all(_is_within(self[value], bounds(dtype)) for value in values)

    def counts(self, loop: For, dtype: Dtype) -> bool:
        """Whether a counter of `dtype` runs `loop` up to its stop, and one step past it, without wrapping."""
        (_, stop), (least, step) = self[loop.stop], self[loop.step]
        return least > 0 and self.fits(dtype, loop.start, loop.stop) and stop - 1 + step <= bounds(dtype)[1]

    def _parameters(self, kernel: Kernel) -> None:
        """The unit stride of each tensor, and the extents and the offset of a narrow one."""
        facts = {each.name: each for each in self.context.facts}
        for param in kernel.params:
            name, _, field = (param.name or "").rpartition("_")
            if name in facts and field == f"s{facts[name].unit}":
                self.known[param] = 1, 1
            elif name in facts and facts[name].narrow and (field == "off" or EXTENT.fullmatch(field)):
                self.known[param] = 0, NARROW_ELEMENTS - 1
                self.factors[param] = name, frozenset({field})

    def _follow(self, region: Region) -> tuple[Value, ...] | None:
        """Work out the operations of `region` in order. Returns what its end hands on, None where it leaves."""
        for op in region.ops:
            match op:
                case For() | While():
                    self._loop(op)
                case If():
                    self._branch(op)
                case _ if op.results and is_integral(op.results[0].type):
                    self._keep(op.results[0], self._found(op))
        match region.ops[-1:]:
            case (Yield(values=values) | Condition(values=values),):
                return values
            case (last,) if last.ends_region:
                return None
        return ()

    def _keep(self, value: Value, found: Range | None) -> None:
        """Note the range of `value`, its type's own for one that says nothing or leaves the type and wraps."""
        whole = bounds(element(value.type))
        self.known[value] = found if found is not None and _is_within(found, whole) else whole

    def _found(self, op: Op) -> Range | None:
        match op:
            case Const(value=int(number)):
                return int(number), int(number)
            case Index():
                return self._coordinate(op)
            case Cast() if is_integral(op.x.type):
                if op.x in self.factors:
                    self.factors[op.results[0]] = self.factors[op.x]
                return self[op.x]
            case Binary():
                return self._computed(op)
            case Unary(op=Arith.NEG):
                return -self[op.x][1], -self[op.x][0]
            case Select():
                then, other = (self._given(op.cond, holds=holds) for holds in (True, False))
                return _join(then.get(op.then, self[op.then]), other.get(op.other, self[op.other]))
            case Math(fn=Fn.MAXIMUM | Fn.MINIMUM as fn):
                pick = max if fn is Fn.MAXIMUM else min
                return pick(self[arg][0] for arg in op.args), pick(self[arg][1] for arg in op.args)
        return None

    def _coordinate(self, op: Index) -> Range | None:
        """A coordinate of the launch, whose blocks and threads are bounded."""
        match op.kind:
            case IndexKind.BLOCK_DIM:
                return 1, self.context.threads
            case IndexKind.THREAD_ID | IndexKind.THREAD_RANK | IndexKind.LANE_ID | IndexKind.GROUP_ID:
                return 0, self.context.threads - 1
            case IndexKind.GRID_DIM if self.blocks:
                self.factors[op.results[0]] = GRID, frozenset({op.axis})
                return 1, self.blocks
            case IndexKind.BLOCK_ID | IndexKind.BLOCK_RANK if self.blocks:
                return 0, self.blocks - 1
        return None

    def _computed(self, op: Binary) -> Range | None:
        """The range of an operation of two operands. Different extents of one grid, or of one tensor, multiply to
        its blocks, or its elements, at most."""
        self.tests[op.results[0]] = op
        if not (is_integral(op.lhs.type) and is_integral(op.rhs.type)):
            return None
        one, other = self.factors.get(op.lhs), self.factors.get(op.rhs)
        if op.op in PRODUCTS and one and other and one[0] == other[0] and one[1].isdisjoint(other[1]):
            self.factors[op.results[0]] = one[0], one[1] | other[1]
            return (1, self.blocks) if one[0] == GRID else (0, NARROW_ELEMENTS - 1)
        return _arithmetic(op.op, self[op.lhs], self[op.rhs])

    def _branch(self, op: If) -> None:
        """Both arms, each over what the condition says there."""
        found: dict[Value, Range] = {}
        for region, holds in ((op.then, True), (op.orelse, False)):
            given = self._given(op.cond, holds=holds)
            before = {value: self[value] for value in given}
            self.known |= given
            for result, value in zip(op.results, self._follow(region) or (), strict=False):
                if is_integral(result.type):
                    found[result] = _join(self[value], found.get(result, self[value]))
            self.known |= before
        for result, span in found.items():
            self._keep(result, span)

    def _loop(self, op: For | While) -> None:
        """Raise the range of each carried value until one more trip keeps it.

        A loop inside another starts from where it settled before, since what enters it only grows."""
        if isinstance(op, For):
            trip, args = partial(self._for_trip, op), op.body.args[1:]
        else:
            trip, args = partial(self._while_trip, op), op.cond.args
        carried = {
            arg: _join(self[init], self.known.get(arg, self[init]))
            for arg, init in zip(args, op.inits, strict=True)
            if is_integral(arg.type)
        }
        while True:
            self.known |= carried
            handed = dict(zip(args, trip() or op.inits, strict=True))
            wider = {arg: _join(span, self[handed[arg]]) for arg, span in carried.items()}
            if wider == carried:
                break
            carried = {arg: _raised(span, carried[arg]) for arg, span in wider.items()}
        ends = args if isinstance(op, For) else _passed(op.cond)
        for result, value in zip(op.results, ends, strict=True):
            if is_integral(result.type):
                self._keep(result, self[value])

    def _for_trip(self, op: For) -> tuple[Value, ...] | None:
        """One trip of a counted loop, whose index stops short of its bound."""
        (low, _), (_, stop) = self[op.start], self[op.stop]
        self._keep(op.body.args[0], (low, max(low, stop - 1)) if self[op.step][0] > 0 else None)
        return self._follow(op.body)

    def _while_trip(self, op: While) -> tuple[Value, ...] | None:
        """One trip of a loop on a condition, which says more of what it passes to the body."""
        self._follow(op.cond)
        given = self._given(op.cond.ops[-1].operands()[0], holds=True)
        for arg, value in zip(op.body.args, _passed(op.cond), strict=True):
            if is_integral(arg.type):
                self.known[arg] = given.get(value, self[value])
        return self._follow(op.body)

    def _given(self, cond: Value, *, holds: bool) -> dict[Value, Range]:
        """The ranges of the values that `cond` compares, where it `holds` or where it does not."""
        found: dict[Value, Range] = {}
        for test, true in self._comparisons(cond, holds=holds):
            order = test.op if true else OPPOSITE[test.op]
            less, more = (test.rhs, test.lhs) if order in SWAPPED else (test.lhs, test.rhs)
            gap = int(SWAPPED.get(order, order) is Arith.LT)
            (low, high), (least, most) = (found.get(value, self[value]) for value in (less, more))
            if low + gap <= most:
                found[less], found[more] = (low, min(high, most - gap)), (max(least, low + gap), most)
        return found

    def _comparisons(self, cond: Value, *, holds: bool) -> Iterator[tuple[Binary, bool]]:
        """The comparisons of integers that must hold, or must fail, for `cond` to be `holds`."""
        match self.tests.get(cond):
            case Binary(op=Arith.LAND | Arith.LOR) as both if (both.op is Arith.LAND) == holds:
                yield from chain(*(self._comparisons(side, holds=holds) for side in (both.lhs, both.rhs)))
            case Binary(op=op) as test if op in OPPOSITE and is_integral(test.lhs.type) and is_integral(test.rhs.type):
                yield test, holds


def bounds(dtype: Dtype) -> Range:
    """The least and the largest number of an integer type. A Python int is the i64 a launch passes."""
    bits = I64.bits if dtype == PY_INT else dtype.bits
    return (0, 2**bits - 1) if dtype.kind is Kind.UINT else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)


def _arithmetic(op: Arith, one: Range, other: Range) -> Range | None:
    """The range of an operation from those of its operands, None where they say nothing."""
    match op:
        case Arith.ADD | Arith.WADD:
            return one[0] + other[0], one[1] + other[1]
        case Arith.SUB | Arith.WSUB:
            return one[0] - other[1], one[1] - other[0]
        case Arith.MUL | Arith.WMUL:
            corners = [a * b for a, b in product(one, other)]
            return min(corners), max(corners)
    return _positive(op, one, other) if min(one[0], other[0]) >= 0 else None


def _positive(op: Arith, one: Range, other: Range) -> Range | None:
    """`_arithmetic` of the operations read only over numbers that are not negative. A division by zero is by one."""
    match op:
        case Arith.DIV:
            return one[0] // max(other[1], 1), one[1] // max(other[0], 1)
        case Arith.MOD:
            return 0, min(one[1], max(other[1] - 1, 0))
        case Arith.AND:
            return 0, min(one[1], other[1])
        case Arith.OR | Arith.XOR:
            return 0, 2 ** max(one[1], other[1]).bit_length() - 1
        case Arith.SHL if other[1] < I64.bits:
            return one[0] << other[0], one[1] << other[1]
        case Arith.SHR:
            return one[0] >> min(other[1], I64.bits), one[1] >> min(other[0], I64.bits)
    return None


def _is_within(inner: Range, outer: Range) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _join(one: Range, other: Range) -> Range:
    return min(one[0], other[0]), max(one[1], other[1])


def _passed(cond: Region) -> Sequence[Value]:
    """The values the condition region of a `while` passes to its body, and out when it ends."""
    return cond.ops[-1].operands()[1:]


def _raised(span: Range, was: Range) -> Range:
    """`span` with each bound that moved since `was` at the next of `LEVELS`."""
    low = span[0] if span[0] == was[0] else max((level for level in LEVELS if level <= span[0]), default=span[0])
    high = span[1] if span[1] == was[1] else min((level for level in LEVELS if level >= span[1]), default=span[1])
    return low, high


__all__ = ["Range", "Ranges", "bounds"]
