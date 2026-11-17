"""Renders the checked expressions of a tile-only kernel as cuTile Python expressions.

cuTile loads and stores whole tiles at tile-space indices, so a tile that starts at element `s` with extent `n` is index
`s // n`. The translator emits that index only where it can prove `s` is a multiple of `n`: a block index scaled by a
multiple of `n`, a loop variable whose start and step are multiples of `n`, or a sum of such values. Anything else is
refused, since cuTile would read another tile.
"""

import math

from krn.compiler.dtypes import BF16, F16, F32, F64, I32, I64, U8, U16, U32, U64, Dtype, Kind, sint
from krn.compiler.ir import (
    Atomic,
    Binary,
    Cast,
    Const,
    Dim,
    Expr,
    Fill,
    Fn,
    For,
    FragmentRead,
    FromFragment,
    Intrinsic,
    Load,
    Local,
    Math,
    Op,
    Param,
    Reduce,
    Reduction,
    Relayout,
    Select,
    SliceExpr,
    Stmt,
    TensorRef,
    TileLoad,
    Transpose,
    Truncate,
    Unary,
    Var,
    tile_shape,
)
from krn.errors import TargetError
from krn.frontend.memory import Space

from .refusal import Refusal

CT_DTYPES: dict[Dtype, str] = {
    F16: "float16",
    BF16: "bfloat16",
    F32: "float32",
    F64: "float64",
    sint(8): "int8",
    sint(16): "int16",
    I32: "int32",
    I64: "int64",
    U8: "uint8",
    U16: "uint16",
    U32: "uint32",
    U64: "uint64",
}
BINARY: dict[Op, str] = {
    Op.ADD: "+",
    Op.SUB: "-",
    Op.MUL: "*",
    Op.LT: "<",
    Op.LE: "<=",
    Op.GT: ">",
    Op.GE: ">=",
    Op.EQ: "==",
    Op.NE: "!=",
}
AXES = {"x": 0, "y": 1, "z": 2}
THREAD_LEVEL_EXPRESSIONS = (Atomic, FragmentRead, FromFragment, Load, Relayout)
# The libm functions cuTile has as elementwise calls on a whole tile, by their printed name. The DSL names are
# cuda.tile's (ct.exp takes a tile); the card round checks each of them on a card.
TILE_MATH: dict[str, str] = {
    "libm.cos": "cos",
    "libm.exp": "exp",
    "libm.exp2": "exp2",
    "libm.log": "log",
    "libm.log2": "log2",
    "libm.rsqrt": "rsqrt",
    "libm.sin": "sin",
    "libm.sqrt": "sqrt",
    "libm.tan": "tan",
    "libm.tanh": "tanh",
}
MATH_FN: dict[Fn, str] = {Fn.EXP: "exp", Fn.LOG: "log", Fn.SQRT: "sqrt", Fn.RSQRT: "rsqrt"}  # the IR's Math nodes


class CuTileExpressions:
    """Renders expressions. `loops` holds the loop statements in scope, which decide whether a loop variable is a
    multiple of a tile extent. `bound` holds a Local's value at each use of its name.

    Names: `ct.sum` is cuda.tile.sum (published docs, keepdims and axis). The other `ct.` names (ct.exp, ct.tanh and the
    rest of TILE_MATH and MATH_FN) are not checked against an installed cuda.tile, which is Linux-only: the card round
    verifies every one of them."""

    def __init__(self) -> None:
        self.loops: dict[str, For] = {}
        self.bound: dict[str, str] = {}  # a Local's rendered value, read at each use of its name

    def render(self, expr: Expr) -> str:
        match expr:
            case Const(value=value):
                return _literal(value)
            case Var(name=name) if name in self.bound:
                return self.bound[name]
            case Var(name=name) | Param(path=(name,)):
                return name
            case Local(name=name, value=value, body=body):
                self.bound[name] = f"({self.render(value)})"
                try:
                    return self.render(body)
                finally:
                    del self.bound[name]
            case Reduce(op=Reduction.SUM, operand=operand, axis=axis, keepdims=keepdims):
                # ct.sum is cuda.tile.sum in the published docs; the card round checks it against the installed package
                return f"ct.sum({self.render(operand)}, axis={axis}, keepdims={keepdims})"
            case Dim(tensor=tensor, axis=axis):
                return f"{_array(tensor, expr)}.shape[{axis}]"
            case Intrinsic(name=name) if _block_axis(name) is not None:
                return f"ct.bid({_block_axis(name)})"
            case Unary(op=Op.NEG, operand=operand):
                return f"(-{self.render(operand)})"
            case Binary(op=Op.DIV, lhs=lhs, rhs=rhs) if expr.dtype.is_float:
                return f"({self.render(lhs)} / {self.render(rhs)})"
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in BINARY:
                return f"({self.render(lhs)} {BINARY[op]} {self.render(rhs)})"
            case Cast(operand=operand) if not isinstance(expr, Truncate) and not expr.shape and _integer(expr, operand):
                return self.render(operand)  # a checked integer conversion: the value already fits its new type
            case Cast(operand=operand) if not isinstance(expr, Truncate) and expr.shape and operand.shape:
                return f"ct.astype({self.render(operand)}, ct.{_ct_dtype(expr)})"
            case Intrinsic(name=name, args=(operand,)) if name in TILE_MATH and expr.shape:
                return f"ct.{TILE_MATH[name]}({self.render(operand)})"
            case Math(fn=fn, args=(operand,)) if fn in MATH_FN and expr.shape:
                return f"ct.{MATH_FN[fn]}({self.render(operand)})"
            case Transpose(operand=operand) if len(operand.shape) == 2:
                return f"ct.permute({self.render(operand)}, (1, 0))"
            case Select(cond=cond, then=then, orelse=orelse) if expr.shape:
                return f"ct.where({self.render(cond)}, {self.render(then)}, {self.render(orelse)})"
            case Fill(value=value, space=Space.REGISTERS) if expr.shape:
                return f"ct.full({expr.shape!r}, {_literal(value.value)}, dtype=ct.{_ct_dtype(expr)})"
            case TileLoad(tensor=tensor, slices=slices):
                return self._load(tensor, slices, expr)
            case _:
                raise _refusal(expr)

    def store(self, tensor: TensorRef, slices: tuple[SliceExpr, ...], value: Expr, step: Stmt) -> str:
        """The call that writes the tile `value` at `slices`; cuTile ignores the lanes past the tensor's end."""
        return f"ct.store({_array(tensor, step)}, index={self._index(slices, step)}, tile={self.render(value)})"

    def _load(self, tensor: TensorRef, slices: tuple[SliceExpr, ...], expr: Expr) -> str:
        array, index, shape = _array(tensor, expr), self._index(slices, expr), tile_shape(slices)
        return f"ct.load({array}, index={index}, shape={shape!r}, padding_mode=ct.PaddingMode.ZERO)"

    def _index(self, slices: tuple[SliceExpr, ...], step: Stmt | Expr) -> str:
        """The tile-space index of a tile read or written at `slices`, as a tuple literal."""
        return f"({', '.join(self._tile_index(sl, step) for sl in slices)},)"

    def _tile_index(self, sl: SliceExpr, step: Stmt | Expr) -> str:
        if sl.squeeze or sl.stop is not None:
            raise Refusal.open(step)
        if (index := self._multiple(sl.start, sl.extent)) is None:
            raise Refusal.unaligned(sl.extent, step)
        return index

    def _multiple(self, start: Expr, extent: int) -> str | None:
        """The index of `start` in tiles of `extent`, or None when `start` is not provably a multiple of it."""
        match start:
            case Const(value=int() as value) if value % extent == 0:
                return str(value // extent)
            case Var(name=name) if self._steps_by_tiles(name, extent):
                return f"({name} // {extent})"
            case Binary(op=Op.MUL, lhs=lhs, rhs=Const(value=int() as value)) if value % extent == 0:
                return _scaled(self.render(lhs), value // extent)
            case Binary(op=Op.MUL, lhs=Const(value=int() as value), rhs=rhs) if value % extent == 0:
                return _scaled(self.render(rhs), value // extent)
            case Binary(op=Op.ADD, lhs=lhs, rhs=rhs):
                left, right = self._multiple(lhs, extent), self._multiple(rhs, extent)
                if left is not None and right is not None:
                    return f"({left} + {right})"
        return None

    def _steps_by_tiles(self, name: str, extent: int) -> bool:
        """Whether the loop `name` starts and steps by multiples of `extent`, so every value it takes is one."""
        loop = self.loops.get(name)
        return loop is not None and loop.step % extent == 0 and self._multiple(loop.lo, extent) is not None


def _refusal(expr: Expr) -> TargetError:
    if isinstance(expr, Math):
        return Refusal.unsupported(f"the {expr.fn} function", expr.span)  # named by function, not by node type
    if isinstance(expr, Intrinsic) and expr.shape and expr.name.startswith("libm."):
        return Refusal.open(expr)  # a tile function the translator has no call for yet, not a thread-level one
    if isinstance(expr, (*THREAD_LEVEL_EXPRESSIONS, Intrinsic)):
        return Refusal.thread_level(expr)
    return Refusal.open(expr)


def _integer(expr: Expr, operand: Expr) -> bool:
    return all(e.dtype.is_int or e.dtype.kind is Kind.PY_INT for e in (expr, operand))


def _scaled(index: str, factor: int) -> str:
    return index if factor == 1 else f"({index} * {factor})"


def _block_axis(name: str) -> int | None:
    head, _, axis = name.rpartition(".")
    return AXES.get(axis) if head == "block.index" else None


def _array(tensor: TensorRef, expr: Stmt | Expr) -> str:
    """The cuTile array a launch tensor is: its one parameter name, which only a flat launch tensor has."""
    if tensor.space is not Space.GLOBAL or len(tensor.path) != 1:
        raise Refusal.open(expr)
    return tensor.path[0]


def _ct_dtype(expr: Expr) -> str:
    if (name := CT_DTYPES.get(expr.dtype)) is None:
        raise Refusal.open(expr)
    return name


def _literal(value: int | float | bool) -> str:
    if isinstance(value, float) and not math.isfinite(value):
        return f"float({str(value)!r})"
    return repr(value)
