from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from math import inf
from typing import TYPE_CHECKING

from ...errors import CaptureError
from ..dtypes import I32, I64, PY_INT, U1, U32, Dtype, Kind, folded
from ..ir import (
    Arange,
    Binary,
    Cast,
    Const,
    Expr,
    Fill,
    Load,
    Local,
    Op,
    Reduce,
    Reduction,
    Reshape,
    Select,
    SliceExpr,
    SliceType,
    Space,
    TensorRef,
    TileLoad,
    TileType,
    Transpose,
    Var,
    is_elementwise,
    mapped,
    tile_shape,
)
from ..validity import children
from .constants import ADDS, JOINS, SUBTRACTS
from .exceptions import Kept
from .one_pass import Counted
from .terms import Place, as_type, nodes, swaps

if TYPE_CHECKING:
    from .loops import RowLoops

WORD = 32


@dataclass
class Row:
    """The passes of a loop at once: what they compute for an expression is a tile with an element a pass.

    carried: the locals and the elements that take a value from one pass to the next.
    start: what the passes count from, `first` as a number.
    done: what the passes give for a node, by its identity, beside the node.
    expected: the nodes that something will ask for, by their identity, and `uses`, how many of them read each node.
    extent: the number of passes.
    missing: the refusal that asks the launch for a length, where the capture does not have it yet.
    moving: whether a node differs from pass to pass, by its identity, beside the node.
    tiles: what one of `carried` holds as each pass starts."""

    around: RowLoops
    loop: Counted
    carried: Collection[Place]
    start: Expr
    done: dict[int, tuple[Expr, Expr]] = field(default_factory=dict)
    expected: dict[int, Expr] = field(default_factory=dict)
    extent: int = 1
    first: int = 0
    missing: CaptureError | None = None
    moving: dict[int, tuple[Expr, bool]] = field(default_factory=dict)
    tiles: dict[Place, Expr] = field(default_factory=dict)
    uses: Counter[int] = field(default_factory=Counter)

    def __post_init__(self) -> None:
        self.index, self.span = self.loop.index, self.loop.index.span
        start, stop = self.count(self.start), self.count(self.loop.stop)
        if self.missing is None and (start is None or stop is None or stop <= start):
            raise Kept
        self.first = start or 0
        self.extent = 1 if start is None or stop is None else stop - start

    def _accumulator(self, kind: Reduction, term: Expr, kept: Dtype) -> Dtype:
        """The type in which a fold of `term` into `kept` adds: a word at least, more if terms need it."""
        if kept.is_float and kept.bits <= I64.bits:
            return folded(kept)[0] if kind in JOINS else kept
        if kept.kind is Kind.PY_INT:
            most = _largest(term) * (self.extent if kind is Reduction.SUM else 1)
            return I32 if kind is not Reduction.PROD and most < 2 ** (WORD - 1) else I64
        if not kept.is_int:
            raise Kept
        return kept if kept.bits >= WORD else I32 if kept.signed else U32

    def _beside(self, value: Expr, shape: tuple[int, ...]) -> Expr:
        """What each pass gives for `value`, an operand of a row of `shape`, in which it may stand for each element."""
        found = self.whole(value)
        if not self.moves(value) or value.shape == shape:
            return found
        if value.shape:
            raise Kept
        return Reshape(TileType(found.dtype, (self.extent, *(1 for _ in shape))), found, span=found.span)

    def _repeated(self, term: Expr, acc: Dtype, dtype: Dtype) -> Expr:
        """The sum of a `term` that every pass gives alike."""
        if isinstance(term, Const) and dtype.is_py:
            return replace(term, type=dtype, value=term.value * self.extent)
        times = Const(acc, self.extent, span=self.span)
        return as_type(dtype, Binary(acc, Op.WMUL, as_type(acc, self.whole(term)), times, span=self.span))

    def _slope(self, place: Expr) -> int:
        """How far `place` moves from one pass to the next."""
        if not self.moves(place):
            return 0
        match place:
            case Var() if place == self.index:
                return 1
            case Cast(operand=operand):
                return self._slope(operand)
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in (*ADDS, *SUBTRACTS):
                return self._slope(lhs) + (1 if op in ADDS else -1) * self._slope(rhs)
        raise Kept

    def _stacked(self, load: TileLoad) -> Expr:
        """The rows that the passes load, one above another."""
        moved = [each.squeeze and self.moves(each) for each in load.slices]
        window = self.window(load.tensor, tuple(each.start for each in load.slices))
        if sum(moved) != 1:
            raise Kept
        slices = tuple(new if moves else old for moves, new, old in zip(moved, window, load.slices, strict=True))
        tile = TileLoad(TileType(load.dtype, tile_shape(slices)), load.tensor, slices, span=load.span)
        if moved.index(True) < [each.squeeze for each in load.slices].index(False):
            return tile
        return Transpose(TileType(load.dtype, (self.extent, *load.shape)), tile, span=load.span)

    def _whole(self, value: Expr) -> Expr:
        """What each pass gives for the node `value`, which differs from pass to pass."""
        kind = TileType(value.dtype, (self.extent, *value.shape))
        match value:
            case Cast(operand=Var() as place) | (Var() as place) if place == self.index:
                first = Const(I32, self.first, span=self.span)
                return as_type(value.dtype, Arange(TileType(I32, (self.extent,)), 0, first, span=self.span))
            case Var() | Load() if value in self.tiles:
                return self.tiles[value]
            case Load(tensor=tensor, index=index) if not tensor.type.dtype.sub_byte:
                stored = TileType(tensor.type.dtype, (self.extent,))
                return TileLoad(stored, tensor, self.window(tensor, index), span=value.span)
            case TileLoad() if len(value.shape) == 1:
                return self._stacked(value)
            case Reduce(operand=operand) if len(operand.shape) == 1 and not value.shape:
                return replace(value, type=kind, operand=self.whole(operand), axis=1)
            case _ if is_elementwise(value) and not isinstance(value, Local):
                return replace(mapped(value, lambda each: self._beside(each, value.shape)), type=kind)
        raise Kept

    def count(self, value: Expr) -> int | None:
        """The number that `value` is at this launch, None where the capture cannot tell."""
        try:
            return self.around.count(value)
        except CaptureError as needs:
            self.missing = self.missing or needs
        return None

    def expects(self, *values: Expr) -> None:
        """Note what `values` share, so that it is computed once."""
        fresh = {id(each): each for each in nodes(*values) if id(each) not in self.expected}
        self.expected |= fresh
        self.uses.update(id(child) for each in fresh.values() for child in children(each))

    def fold(self, kind: Reduction, term: Expr, dtype: Dtype) -> Expr:
        """The fold of what the passes find, in `dtype`. Flags are counted, and narrow types fold in 32 bits."""
        match term:
            case Cast(operand=Reduce(op=Reduction.SUM) as counted) if kind is Reduction.SUM and counted.dtype.is_int:
                return as_type(dtype, self.fold(kind, counted, counted.dtype))
            case Select(cond=flag, then=Const(value=1), orelse=Const(value=0)) | Cast(operand=flag) if (
                kind is Reduction.SUM and flag.dtype == U1
            ):
                term = as_type(I32, flag)
        kept = dtype if not dtype.is_float or term.dtype.is_float else term.dtype
        acc = self._accumulator(kind, term, kept)
        self.expects(term)
        if kind is Reduction.SUM and not acc.is_float and not self.moves(term):
            return self._repeated(term, acc, dtype)
        operand = as_type(acc, self.tile(term))
        if isinstance(operand, Reduce) and operand.op is kind and operand.acc == acc:
            rows, columns = operand.operand.shape
            shorter = TileType(operand.dtype, (min(rows, columns),))
            operand = replace(operand, type=shorter, axis=int(rows <= columns))
        result = kept if kept.is_float else acc
        return as_type(dtype, Reduce(result, kind, operand, axis=0, keepdims=False, acc=acc, span=self.span))

    def moves(self, value: Expr) -> bool:
        """Whether `value` differs from pass to pass."""
        if id(value) not in self.moving:
            own = value == self.index or value in self.carried
            self.moving[id(value)] = value, own or any(map(self.moves, children(value)))
        return self.moving[id(value)][1]

    def tile(self, value: Expr) -> Expr:
        """What each pass gives for `value`, a tile also where they all give one number."""
        found = self.whole(value)
        return found if found.shape else Fill(TileType(found.dtype, (self.extent,)), found, span=found.span)

    def whole(self, value: Expr) -> Expr:
        """What each pass gives for `value`: a tile, or the number itself where they all give one."""
        if id(value) not in self.done:
            if self.moves(value):
                found, held = self._whole(value), self.uses[id(value)] > 1 and not isinstance(value, Load | Var)
            else:
                found, held = value, any(isinstance(each, Load) for each in nodes(value))
            self.done[id(value)] = value, self.around.hold(found) if held else found
        return self.done[id(value)][1]

    def window(self, tensor: TensorRef, index: tuple[Expr, ...]) -> tuple[SliceExpr, ...]:
        """The elements of `tensor` that the passes take, which lie one after another along one axis."""
        slopes = [self._slope(each) for each in index]
        if tensor.space is not Space.GLOBAL or sorted(slopes) != [*(0,) * (len(index) - 1), 1]:
            raise Kept
        axis, items = slopes.index(1), [*index]
        place = self.count(swaps({self.index: Const(self.index.type, self.first, span=self.span)})(index[axis]))
        extent = self.count(self.around.owner.axis_extent(tensor, axis, self.span))
        if self.missing is None and (place is None or extent is None or not 0 <= place <= extent - self.extent):
            raise Kept
        start = Const(PY_INT, place or 0, span=self.span)
        items[axis] = SliceExpr(SliceType(self.extent), start, span=self.span, inside=True)
        return self.around.owner.squeezed(items, tensor)


def _largest(value: Expr) -> float:
    """A bound of an integer's size, infinite where its form shows none."""
    match value:
        case Const(value=held):
            return abs(held)
        case Select(then=then, orelse=orelse):
            return max(_largest(then), _largest(orelse))
        case Cast(operand=operand):
            return _largest(operand)
    return 2**value.dtype.bits if value.dtype.is_int and value.dtype.bits < WORD else inf
