"""The valid box of a tile in the printed kernel: per axis, the half-open interval of
valid lanes in tile coordinates, and a tile that cannot be invalid has its full box. A count's lanes are the logical
rows of its operand, the rows inside the box on every axis but the counted one, so a row past the tensor's edge reports
no empty row while a logical row with no valid lane along the axis still reports one. A box is the same in every lane
of a tile, so each bound is one i64 operand, and a masked tile variable keeps its box in local scalars beside its
values.
"""

from krn.compiler.ir import (
    Binary,
    Bitcast,
    Blocked,
    Cast,
    Conv,
    Expr,
    Intrinsic,
    Local,
    Math,
    Reduce,
    Reduction,
    Relayout,
    Repeat,
    Reshape,
    Select,
    SliceExpr,
    TensorRef,
    TileLoad,
    Transpose,
    Truncate,
    Unary,
    Unfold,
    Var,
    inlined,
    is_elementwise,
)
from krn.compiler.validity import can_be_invalid, children
from krn.errors import TargetError
from krn.frontend.memory import Space

from .function import Function
from .llvm_type import TARGET
from .scalars import Scalars

Box = tuple[tuple[str, str], ...]  # per axis, the (low, high) i64 operands of the half-open interval of valid lanes
SIDES = ("low", "high")
UNPRINTED = "its logical rows are not printed yet, so a count over it is not lowered"


def tensor_extent(tensor: TensorRef, axis: int) -> str:
    """The extent of a tensor along an axis: a shared array's count, or a launch tensor's extent field."""
    return str(tensor.extent) if tensor.space is Space.SHARED else f"%{tensor.dim(axis)[-1]}"


def _full(shape: tuple[int, ...]) -> Box:
    return tuple(("0", str(n)) for n in shape)


def _slot(name: str, axis: int, side: str) -> str:
    return f"{name}.box{axis}.{side}"


class Boxes:
    """The boxes of the tiles of one printed kernel. `masked` names the tile variables that can hold invalid lanes,
    whose boxes are kept in scalars; the box of any other tile is computed from its expression."""

    def __init__(self, function: Function, scalars: Scalars, masked: frozenset[str]) -> None:
        self.function = function
        self.scalars = scalars
        self.masked = masked

    def declare(self, name: str, rank: int) -> None:
        """Declares the scalars that keep the box of the masked variable `name`: a low and a high bound per axis."""
        for axis in range(rank):
            for side in SIDES:
                self.function.local(_slot(name, axis, side), "i64")

    def store(self, name: str, box: Box) -> None:
        """Keeps `box` as the box of the masked variable `name`."""
        for axis, (low, high) in enumerate(box):
            self.function.store(_slot(name, axis, "low"), low)
            self.function.store(_slot(name, axis, "high"), high)

    def box(self, expr: Expr) -> Box:
        """The box of the tile `expr`. A tile that cannot be invalid has its full box, so a count over it has every row
        logical."""
        if not expr.shape or not can_be_invalid(expr, self.masked):
            return _full(expr.shape)
        match expr:
            case Var(name=name):
                return self._kept(name, len(expr.shape))
            case TileLoad(tensor=tensor, slices=slices):
                return self._tile_load(tensor, slices)
            case Local():
                return self.box(inlined(expr))
            case Reduce():
                return self._reduced(expr)
            case Transpose(operand=operand):
                return tuple(reversed(self.box(operand)))
            case Relayout(operand=operand):
                return self.box(operand)
            case Conv(operand=operand, block=block):
                return tuple(
                    (low, self._sub(high, str(k - 1))) for (low, high), k in zip(self.box(operand), block, strict=True)
                )
            case Repeat(operand=operand, factors=factors):
                return tuple(
                    (self._scale(low, f), self._scale(high, f))
                    for (low, high), f in zip(self.box(operand), factors, strict=True)
                )
            case Reshape(operand=operand):
                return self._reshaped(self.box(operand), operand.shape, expr.shape)
            case Unfold(operand=operand, size=size, step=step):
                return self._unfolded(self.box(operand), size, step)
            case Binary() | Unary() | Cast() | Bitcast() | Truncate() | Math() | Select() | Intrinsic() if (
                is_elementwise(expr)
            ):
                return self._lanewise(expr)
            case Blocked():  # a block has no box of its own, so the operand's box stands for it
                return self._lanewise(expr)
        raise TargetError(
            f"the logical rows of {type(expr).__name__}",
            TARGET,
            UNPRINTED,
            "materialize the expression into a tile, then count over that tile",
            span=expr.span,
        )

    def logical_conditions(self, count: Reduce, idx: tuple[str, ...]) -> list[str]:
        """The i1 conditions that the row `idx` of `count` is a logical row, which hold together: its coordinate on each
        axis of the operand but the counted one lies inside the operand's box. Its coordinates are `idx`, without the
        counted axis when it is kept as a size-1 axis."""
        operand = count.operand
        if not can_be_invalid(operand, self.masked):
            return []
        box = self.box(operand)
        coordinates = idx[: count.axis] + idx[count.axis + 1 :] if count.keepdims else idx
        axes = [axis for axis in range(len(operand.shape)) if axis != count.axis]
        conditions: list[str] = []
        for axis, coordinate in zip(axes, coordinates, strict=True):
            low, high = box[axis]
            conditions.append(self.function.compute(f"icmp sle i64 {low}, {coordinate}"))
            conditions.append(self.function.compute(f"icmp slt i64 {coordinate}, {high}"))
        return conditions

    def product(self, lhs: Expr, rhs: Expr) -> Box:
        """The box of `lhs @ rhs`, which says where the product has an element.
        It has a row only where a row of `lhs` is valid, and only when `lhs` has a valid lane on the inner axis, and a
        column likewise from `rhs`."""
        (rows, inner), (reduced, cols) = self.box(lhs), self.box(rhs)
        return (
            (rows[0], self._gated(rows[1], inner)),
            (cols[0], self._gated(cols[1], reduced)),
        )

    def holds(self, box: Box, idx: tuple[str, ...]) -> str:
        """The i1 that the coordinates `idx` lie inside `box` on every axis."""
        return self._and(
            [
                condition
                for (low, high), coordinate in zip(box, idx, strict=True)
                for condition in (
                    self.function.compute(f"icmp sle i64 {low}, {coordinate}"),
                    self.function.compute(f"icmp slt i64 {coordinate}, {high}"),
                )
            ]
        )

    def accumulate(self, acc: Var, product: Box) -> None:
        """Keeps the box of the masked accumulator `acc` after a product: its box met with the product's."""
        self.declare(acc.name, len(acc.shape))
        self.store(acc.name, self._meet([self.box(acc), product]))

    def _kept(self, name: str, rank: int) -> Box:
        return tuple(
            (self.function.load(_slot(name, axis, "low")), self.function.load(_slot(name, axis, "high")))
            for axis in range(rank)
        )

    def _tile_load(self, tensor: TensorRef, slices: tuple[SliceExpr, ...]) -> Box:
        """The valid lanes of a tile read at `slices`: each kept axis lies from the start's negative part up to the room
        below the tensor's extent and the axis's valid length."""
        box: list[tuple[str, str]] = []
        for axis, sl in enumerate(slices):
            if sl.squeeze:
                continue
            start = self.scalars.memory.index(sl.start)
            length = str(sl.extent)
            if sl.stop is not None:
                length = self._min(length, self._sub(self.scalars.memory.index(sl.stop), start))
            box.append((self._negative(start), self._min(self._sub(tensor_extent(tensor, axis), start), length)))
        return tuple(box)

    def _reduced(self, reduced: Reduce) -> Box:
        """The box of a reduction: the counted axis is gone, or kept as one lane that is valid when any lane under it
        is, and a count keeps every row."""
        inner = self.box(reduced.operand)
        axis = reduced.axis
        if not reduced.keepdims:
            return inner[:axis] + inner[axis + 1 :]
        if reduced.op is Reduction.COUNT:
            kept = ("0", "1")
        else:
            low, high = inner[axis]
            kept = ("0", self.function.compute(f"select i1 {self._below(low, high)}, i64 1, i64 0"))
        return (*inner[:axis], kept, *inner[axis + 1 :])

    def whole(self, box: Box, shape: tuple[int, ...]) -> str:
        """The i1 that `box` is all of a tile of `shape`, so no lane of the tile is invalid."""
        return self._and(
            [
                condition
                for (low, high), n in zip(box, shape, strict=True)
                for condition in (
                    self.function.compute(f"icmp eq i64 {low}, 0"),
                    self.function.compute(f"icmp eq i64 {high}, {n}"),
                )
            ]
        )

    def _reshaped(self, box: Box, source: tuple[int, ...], shape: tuple[int, ...]) -> Box:
        """The box of a reshaped tile: all of it when the operand is whole, and none of it otherwise."""
        whole = self.whole(box, source)
        return tuple(("0", self.function.compute(f"select i1 {whole}, i64 {n}, i64 0")) for n in shape)

    def _unfolded(self, box: Box, size: int, step: int) -> Box:
        """The box of `unfold[size](step=)`: the windows that lie wholly inside the last axis's valid interval. A low is
        never negative, so the unsigned division rounds up as Python does, and a high below the size takes no window, so
        the signed division is read only where it is not negative."""
        low, high = box[-1]
        rounded = self.function.compute(f"add i64 {low}, {step - 1}")
        first = self.function.compute(f"udiv i64 {rounded}, {step}")
        quotient = self.function.compute(f"sdiv i64 {self._sub(high, str(size))}, {step}")
        windows = self.function.compute(f"add i64 {quotient}, 1")
        short = self.function.compute(f"icmp slt i64 {high}, {size}")
        last = self.function.compute(f"select i1 {short}, i64 0, i64 {windows}")
        return (*box[:-1], (first, last), ("0", str(size)))

    def _scale(self, bound: str, factor: int) -> str:
        return bound if factor == 1 else self.function.compute(f"mul i64 {bound}, {factor}")

    def _and(self, conditions: list[str]) -> str:
        """The i1 that every condition holds, or `true` when there is none."""
        if not conditions:
            return "true"
        total = conditions[0]
        for condition in conditions[1:]:
            total = self.function.compute(f"and i1 {total}, {condition}")
        return total

    def _lanewise(self, expr: Expr) -> Box:
        """The box of an operation over its operands, each aligned to the operation's shape and met: an axis of size one
        that broadcasts is valid on all of its extent or on none."""
        boxes = [self._aligned(self.box(child), child.shape, expr.shape) for child in children(expr) if child.shape]
        return self._meet(boxes) if boxes else _full(expr.shape)

    def _aligned(self, box: Box, shape: tuple[int, ...], target: tuple[int, ...]) -> Box:
        lead = len(target) - len(shape)
        axes: list[tuple[str, str]] = []
        for (low, high), size, width in zip(box, shape, target[lead:], strict=True):
            if size == 1 and width != 1:
                axes.append(("0", self.function.compute(f"select i1 {self._below(low, high)}, i64 {width}, i64 0")))
            else:
                axes.append((low, high))
        return _full(target[:lead]) + tuple(axes)

    def _meet(self, boxes: list[Box]) -> Box:
        """The intersection of boxes: the largest low and the smallest high of each axis."""
        met: list[tuple[str, str]] = []
        for axis in zip(*boxes, strict=True):
            low, high = axis[0]
            for other_low, other_high in axis[1:]:
                low, high = self._max(low, other_low), self._min(high, other_high)
            met.append((low, high))
        return tuple(met)

    def _gated(self, high: str, box_axis: tuple[str, str]) -> str:
        """`high` where the axis `box_axis` has a valid lane, and zero where it has none."""
        return self.function.compute(f"select i1 {self._below(*box_axis)}, i64 {high}, i64 0")

    def _negative(self, start: str) -> str:
        """`max(-start, 0)`, the first valid lane of a tile read from `start`."""
        negative = self.function.compute(f"icmp slt i64 {start}, 0")
        flipped = self._sub("0", start)
        return self.function.compute(f"select i1 {negative}, i64 {flipped}, i64 0")

    def _below(self, low: str, high: str) -> str:
        return self.function.compute(f"icmp slt i64 {low}, {high}")

    def _sub(self, lhs: str, rhs: str) -> str:
        return self.function.compute(f"sub i64 {lhs}, {rhs}")

    def _min(self, lhs: str, rhs: str) -> str:
        below = self.function.compute(f"icmp slt i64 {rhs}, {lhs}")
        return self.function.compute(f"select i1 {below}, i64 {rhs}, i64 {lhs}")

    def _max(self, lhs: str, rhs: str) -> str:
        above = self.function.compute(f"icmp sgt i64 {lhs}, {rhs}")
        return self.function.compute(f"select i1 {above}, i64 {lhs}, i64 {rhs}")
