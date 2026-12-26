"""What a subscript takes of one axis: a place, or the lanes of a slice."""

import ast
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING

from .around import Around
from .blocks import is_library
from .dtypes import I32, I64, PY_INT, Dtype, Kind
from .ir import Binary, Cast, Const, Expr, Fn, Math, Op, Param, Select, SliceExpr, SliceType, Space, TensorRef, Var
from .updates import bare

if TYPE_CHECKING:
    from .builder.names import Names


FAR = 3_000
KEEPS = (Op.ADD, Op.DIV, Op.MUL, Op.SHL, Op.SHR)


def is_natural(place: Expr, around: Around, is_count: Callable[[Expr], bool]) -> bool:
    """Whether `place` is made only of numbers that are never below 0, in ways that keep it so.

    is_count: whether an expression alone is such a number, as a length or a thread's index."""

    def holds(node: Expr) -> bool:
        if is_count(node) or node.dtype.kind is Kind.UINT:
            return True
        match node:
            case Param(path=path):
                return ".".join(path) in around.above
            case Var(name=name) if name in around.ranges:
                low, _, step = around.ranges[name]
                return step > 0 and holds(low)
            case Var(name=name):
                return any(name == var.name for var, _ in around.items) or (
                    name in around.meanings and holds(around.meanings[name])
                )
            case Cast(operand=operand):
                return (node.dtype.kind is not Kind.SINT or node.dtype.bits >= I32.bits) and holds(operand)
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in KEEPS:
                return holds(lhs) and holds(rhs)
            case Binary(op=Op.MOD, rhs=rhs):
                return holds(rhs)
            case Binary(op=Op.AND, lhs=lhs, rhs=rhs):
                return holds(lhs) or holds(rhs)
            case Select(then=then, orelse=orelse) | Math(fn=Fn.MINIMUM, args=(then, orelse)):
                return holds(then) and holds(orelse)
            case Math(fn=Fn.MAXIMUM, args=args):
                return any(map(holds, args))
        return False

    return holds(place)


def signs(place: Expr, around: Around) -> set[bool]:
    """Whether `place` is below 0 in the passes that reach it: both where it varies or cannot be told.

    Each argument is taken to be anything that a launch may give it, and every length to be alike, unless `place` is
    below 0 in all passes then, as `i - kernel.shape[0]` is."""
    if (symbols := around.symbols(place)) is None:
        return {False, True}
    found = _joined(around.below(place, turned, scale) for turned in _turns(symbols, around.above) for scale in (1, 2))
    if found == {True}:
        found |= _joined(around.below(place, {name: 1}, 1) for name, is_length in symbols.items() if is_length)
    return found or {False, True}


def _joined(tried: Iterable[set[bool]]) -> set[bool]:
    """What the trials find together, none run after both answers are known."""
    found: set[bool] = set()
    for each in tried:
        found |= each
        if len(found) > 1:
            break
    return found


def _turns(symbols: Mapping[str, bool], above: Collection[str]) -> Iterator[dict[str, int]]:
    """The arguments among `symbols` as 1 or 0 each, then each of them in turn as another number."""
    held = {name: int(name in above) for name, is_length in symbols.items() if not is_length}
    yield held
    for name, least in held.items():
        yield from ({**held, name: other} for other in ((FAR,) if least else (1, FAR, -1, -FAR)))


class AxisPart:
    """The part `node` of a subscript on an axis of `ref`, which is None for a slice of no tensor."""

    def __init__(self, owner: Names, ref: TensorRef | None, axis: int, node: ast.expr) -> None:
        self.owner, self.ref, self.axis, self.node = owner, ref, axis, node
        self.span = owner.module.span(node)

    def _apart(self, low: Expr, high: Expr) -> int | None:
        """The most that `high - low` can be where both move with one value, as `i - 2` and `i + 3` do."""
        below, above = [*self._reached(low, Op.GT)], [*self._reached(high, Op.LT)]
        return min((more - less for base, less in below for other, more in above if base == other), default=None)

    def _bound(self, node: ast.expr | None, otherwise: int | None = None) -> Expr:
        """A bound as written, or at the end `otherwise`; a constant below 0 counts from the end of the axis."""
        if node is None:
            return self._number(self._length(self.node) if otherwise is None else otherwise)
        match bound := self.owner.expr(node):
            case Const(value=int(back)) if back < 0 and self.ref is not None:
                return Const(PY_INT, max(0, self._length(node) + back), span=bound.span)
        return bound

    def _from_end(self, ref: TensorRef, index: Expr) -> Expr:
        """`index`, counted from the end of the axis in each pass where it is below 0, as `i - 1` at 0 is."""
        owner, node, around = self.owner, self.node, self.owner.standing()
        counts = owner.is_count(index) or index.dtype.kind is Kind.UINT
        if counts or bare(index) in {var for var, _ in around.items}:
            return index
        index = owner.convert(I64, index, node) if index.dtype.kind is Kind.SINT and index.dtype.bits < 32 else index
        extent, below = owner.axis_extent(ref, self.axis, self.span), self._signs(index)
        if around.leaves(index, extent):
            raise owner.error(
                node,
                f"the last passes of the loop reach past the end of axis {self.axis} of `{'.'.join(ref.path)}`, "
                "however long it is. Instead: loop over fewer passes, or put the access under an `if`",
            )
        if True not in below or (False in below and is_library(owner.module)):
            return index
        index = owner.temporary(index) if owner.is_changing(index) else index
        turned = owner.binary(Op.ADD, extent, index, node)
        if False not in below:
            return turned
        test = owner.binary(Op.LT, index, self._number(0), node)
        kept = index if index.type == turned.type else owner.convert(turned.dtype, index, node)
        return Select(turned.type, test, turned, kept, span=self.span)

    def _is_from_zero(self, place: Expr) -> bool:
        """Whether a place is never below 0, as `i + 1` and `max(0, i - 2)` are not."""
        return True not in self._signs(place)

    def _length(self, node: ast.expr) -> int:
        if self.ref is None:
            raise self.owner.error(node, "a slice needs an upper bound")
        return self.owner.whole_extent(self.ref, self.axis, node)

    def _number(self, value: int) -> Const:
        return Const(PY_INT, value, span=self.span)

    def _placed(self, bound: Expr, size: Expr, step: int) -> Expr:
        """A bound as a place on an axis of `size`, counted from the end below 0 and kept on the axis.

        With a step of 1 a bound may pass the end, where the lanes of a tile are invalid."""
        kept = "_bound" if step == 1 else "min(_bound, _size)" if step > 0 else "min(_bound, _size - 1)"
        if not self._is_from_zero(bound):
            kept = f"{kept} if _bound >= 0 else max({0 if step > 0 else -1}, _bound + _size)"
        return self.owner.worked(kept, {"_bound": bound, "_size": size}, self.node)

    def _reached(self, value: Expr, extreme: Op) -> Iterator[tuple[Expr | None, int]]:
        """The values and distances from them that `value` stays below, or above for the greater of two."""
        match self.owner.meant(value):
            case Const(value=int(number)):
                yield None, number
            case Binary(op=Op.ADD | Op.SUB as op, lhs=lhs, rhs=Const(value=int(past))):
                yield from (
                    (base, more + (past if op is Op.ADD else -past)) for base, more in self._reached(lhs, extreme)
                )
            case Select(cond=Binary(op=order, lhs=first, rhs=second), then=then, orelse=orelse) if (
                order is extreme and (then, orelse) == (first, second)
            ):
                yield from (*self._reached(then, extreme), *self._reached(orelse, extreme))
            case found:
                yield found, 0

    def _running(self, ref: TensorRef, lower: ast.expr | None, upper: ast.expr | None) -> SliceExpr:
        """The slice `lower:upper` between places a thread computes, whose lanes past `upper` are invalid.

        The tile is as wide as the bounds can be apart, as 5 for `x[max(0, i - 2) : i + 3]`, or as the whole axis."""
        low, high = (None if each is None else self.owner.expr(each) for each in (lower, upper))
        apart = self._apart(low, high) if low and high and self._is_from_zero(high) else None
        size = self._length(self.node) if apart is None else apart
        whole = self.owner.axis_extent(ref, self.axis, self.span)
        start = self._placed(low, whole, 1) if low else self._number(0)
        stop = self._placed(high, whole, 1) if high else None
        return SliceExpr(SliceType(max(1, size)), start, stop=stop, span=self.span)

    def _signs(self, place: Expr) -> set[bool]:
        """Whether `place` is below 0 in some pass, and whether it is not in some."""
        around = self.owner.standing()
        return {False} if is_natural(place, around, self.owner.is_count) else signs(place, around)

    def _stepped(self, lower: ast.expr | None, upper: ast.expr | None, step: int) -> SliceExpr:
        """The slice `lower:upper:step` of an axis whose length the launch supplies, for a step other than 1.

        The tile has a lane for each element it may hold. Bounds that a thread computes leave the last ones invalid."""
        size, back = self._length(self.node), step < 0
        low, high = (None if each is None else self.owner.expr(each) for each in (lower, upper))
        literal = [each.value if isinstance(each, Const) else each for each in (low, high)]
        if all(each is None or type(each) is int for each in literal):
            places = range(*slice(literal[0], literal[1], step).indices(size))
            if not places:
                text = ast.unparse(self.node)
                raise self.owner.error(self.node, f"a slice takes at least one element, and `{text}` takes none")
            first = self._number(places.start)
            return SliceExpr(SliceType(len(places)), first, span=self.span, inside=True, step=step)
        whole = self._number(size)
        first = self._placed(low, whole, step) if low else self._number(size - 1 if back else 0)
        last = self._placed(high, whole, step) if high else self._number(-1 if back else size)
        most, least = (first, last) if back else (last, first)
        text = f"(_most - _least + {abs(step) - 1}) // {abs(step)}"
        count = self.owner.worked(text, {"_most": most, "_least": least}, self.node)
        return SliceExpr(SliceType(-(-size // abs(step))), first, stop=count, span=self.span, step=step)

    def _width(self, start: Expr, stop: Expr, upper: ast.expr) -> int | None:
        """How far a slice reaches from `start`, None where only a thread can tell."""
        match start, stop:
            case Const(), Const():
                return int(stop.value - start.value)
            case _, Binary(op=Op.ADD, lhs=lhs, rhs=Const(value=int(value))) if lhs == start:
                return value
            case (
                Binary(op=Op.ADD, lhs=low, rhs=Const(value=int(first))),
                Binary(op=Op.ADD, lhs=high, rhs=Const(value=int(last))),
            ) if low == high:
                return last - first
            case (_, Binary(op=Op.ADD, lhs=lhs, rhs=width)) if lhs == start and self.owner.entry_params(width):
                raise self.owner.needs_constant(upper, width, "a slice extent")
            case (Const(), _) if self.owner.entry_params(stop):
                raise self.owner.needs_constant(upper, stop, "a slice extent")
        return None

    def lanes(self) -> SliceExpr:
        """The elements that `start:stop:step`, or `slice(...)`, takes, in their order."""
        node, owner = self.node, self.owner
        written = [node.lower, node.upper, node.step] if isinstance(node, ast.Slice) else [*getattr(node, "args", ())]
        lower, upper, pace = (*([None] if len(written) == 1 else []), *written, None)[:3]
        step = 1 if pace is None else owner.const_value(pace, "the step of a slice")
        if type(step) is not int or step == 0:
            raise owner.error(node, f"the step of a slice is an integer other than 0, got {step}")
        if step != 1:
            return self._stepped(lower, upper, step)
        start = self._bound(lower, 0)
        extent = self._width(start, self._bound(upper), upper or node)
        if extent is None and self.ref is not None:
            return self._running(self.ref, lower, upper)
        if extent is None:
            raise owner.error(
                node,
                f"slice extent must be a capture-time constant (known at capture), got the runtime value "
                f"`{ast.unparse(upper or node)}`; a literal, a target fact, a bool, or an int argument or field is "
                "known at capture. A slice that ends at a runtime stop takes its capacity from "
                "`bounded(start, stop, C)`",
            )
        if extent <= 0:
            raise owner.error(node, f"slice extent must be positive, got {extent}")
        return SliceExpr(SliceType(extent), start, span=self.span, inside=lower is None and upper is None)

    def place(self, ref: TensorRef, index: Expr) -> Expr:
        """The value `index` of the part as a place on the axis, or a slice as it is."""
        dtype = index.type
        if isinstance(dtype, SliceType):
            return index
        if not isinstance(dtype, Dtype) or not (dtype.is_int or dtype == PY_INT):
            raise self.owner.error(self.node, f"index must be an integer or a slice, got {dtype}")
        match index:
            case Const(value=int(place)) if ref.space is Space.SHARED and not -ref.extent <= place < ref.extent:
                message = f"index {place} is outside the extent {ref.extent} of a shared array"
                raise self.owner.error(self.node, message)
        return self._from_end(ref, index)
