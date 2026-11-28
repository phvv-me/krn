"""Renders the checked expressions of a tile-only kernel as CuTe DSL expressions, one element per thread.

A block computes one tile of its output, and each thread owns one element of that tile. So a tile expression is the
expression of its element: `render(expr, coords)` names the element at `coords`, a tuple of Python names with one name
per tile axis. A transposed read swaps the coordinates, and a matrix product sums over a reduction loop. A register tile
variable lives in one thread, so it is read only at the coordinates it was assigned at.
"""

import math

from ...compiler.dtypes import BF16, F16, F32, F64, I32, I64, U8, U16, U32, U64, Dtype, Kind, sint
from ...compiler.ir import (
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
    ParamType,
    Relayout,
    SliceExpr,
    Stmt,
    TensorRef,
    TensorType,
    TileLoad,
    Transpose,
    Truncate,
    Unary,
    Var,
)
from ...errors import TargetError
from ...frontend.memory import Space
from .bounds import Bound, block_axis
from .refusal import Refusal

CUTE_DTYPES: dict[Dtype, str] = {
    F16: "Float16",
    BF16: "BFloat16",
    F32: "Float32",
    F64: "Float64",
    sint(8): "Int8",
    sint(16): "Int16",
    I32: "Int32",
    I64: "Int64",
    U8: "Uint8",
    U16: "Uint16",
    U32: "Uint32",
    U64: "Uint64",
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
BLOCK_INDEX = ("_bx", "_by", "_bz")
THREAD_LEVEL_EXPRESSIONS = (Atomic, FragmentRead, FromFragment, Load, Relayout)
# The libm functions CuTe DSL prints per element, by their printed name: `cute.math` takes one element of the tile at a
# time, so each element of the tile calls it. The DSL names are CuTe DSL's (cute.math.exp); the card round checks each.
CUTE_MATH: dict[str, str] = {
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
type Coords = tuple[str, ...]


class CuTeExpressions:
    """Renders expressions at coordinates. `home` is the thread's own element, `loops` the loops in scope, which decide
    whether a tile start is provably in range, `bound` the rendered value of each `Local` in scope, read at each use of
    its name, and `bounds` the proof obligations of the tiles rendered so far."""

    def __init__(self, home: Coords) -> None:
        self.home = home
        self.loops: dict[str, For] = {}
        self.bound: dict[str, str] = {}
        self.bounds: list[Bound] = []

    def render(self, expr: Expr, coords: Coords) -> str:
        match expr:
            case Const(value=value):
                return _literal(value)
            case Var(name=name) if name in self.bound:
                return self.bound[name]
            case Local(name=name, value=value, body=body):
                self.bound[name] = f"({self.render(value, coords)})"
                try:
                    return self.render(body, coords)
                finally:
                    del self.bound[name]
            case Var(name=name):
                if expr.shape and coords != self.home:
                    raise Refusal.exchange(expr)
                return name
            case Param(path=(name,)):
                return name
            case Dim(tensor=tensor, axis=axis):
                return f"{array(tensor, expr)}.shape[{axis}]"
            case Intrinsic(name=name) if block_axis(name) is not None:
                return BLOCK_INDEX[block_axis(name) or 0]
            case Unary(op=Op.NEG, operand=operand):
                return f"(-{self.render(operand, coords)})"
            case Binary(op=Op.DIV, lhs=lhs, rhs=rhs) if expr.dtype.is_float:
                return f"({self.render(lhs, coords)} / {self.render(rhs, coords)})"
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in BINARY:
                return f"({self.render(lhs, coords)} {BINARY[op]} {self.render(rhs, coords)})"
            case Cast(operand=operand) if not isinstance(expr, Truncate) and not expr.shape and _integer(expr, operand):
                return self.render(operand, coords)  # a checked integer conversion: the value already fits its new type
            case Cast(operand=operand) if not isinstance(expr, Truncate):
                return as_dtype(self.render(operand, coords), operand.dtype, expr.dtype, expr)
            case Intrinsic(name=name, args=(operand,)) if name in CUTE_MATH and expr.shape:
                return f"cute.math.{CUTE_MATH[name]}({self.render(operand, coords)})"
            case Math(fn=fn, args=(operand,)) if fn in MATH_FN and expr.shape:
                return f"cute.math.{MATH_FN[fn]}({self.render(operand, coords)})"
            case Transpose(operand=operand) if len(coords) == 2 and len(operand.shape) == 2:
                return self.render(operand, (coords[1], coords[0]))
            case Fill(value=value, space=Space.REGISTERS):
                return f"{cute_type(expr)}({_literal(value.value)})"
            case TileLoad(tensor=tensor, slices=slices):
                return f"{array(tensor, expr)}[{self.index(tensor, slices, coords, expr)}]"
            case _:
                raise _refusal(expr)

    def index(self, tensor: TensorRef, slices: tuple[SliceExpr, ...], coords: Coords, step: Stmt | Expr) -> str:
        """The element index of a tile read or written at `coords`: each tile axis adds its coordinate to the tile's
        start, and a squeezed axis is one scalar start. Each slice's start is recorded as a bound."""
        if sum(not sl.squeeze for sl in slices) != len(coords):
            raise Refusal.unsupported(f"a tile of rank {len(slices)} in a kernel of rank {len(coords)}", step.span)
        names = iter(coords)
        parts = []
        for axis, sl in enumerate(slices):
            if sl.stop is not None:
                raise Refusal.open(step)
            start = self.render(sl.start, ())
            self.bounds.append(Bound.of(tensor, axis, sl, self.loops, step))
            parts.append(start if sl.squeeze else f"({start} + {next(names)})")
        return ", ".join(parts)


def array(tensor: TensorRef, expr: Stmt | Expr) -> str:
    """The CuTe tensor a launch tensor is: its one parameter name, which only a flat launch tensor has."""
    if tensor.space is not Space.GLOBAL or len(tensor.path) != 1:
        raise Refusal.open(expr)
    return tensor.path[0]


def annotation(kind: ParamType) -> str:
    """The annotation of a parameter of the printed functions: a tensor, or a scalar of the CuTe type of its dtype."""
    if isinstance(kind, TensorType):
        return "cute.Tensor"
    if isinstance(kind, Dtype):
        return f"cutlass.{_name(kind)}"
    raise Refusal.unsupported(f"a {type(kind).__name__} parameter", None)


def cute_type(expr: Expr) -> str:
    return f"cutlass.{_name(expr.dtype, expr)}"


def as_dtype(text: str, source: Dtype, target: Dtype, step: Stmt | Expr) -> str:
    """The text converted from `source` to `target`; a value already of the target dtype is left as it is."""
    if source == target:
        return text
    return f"({text}).to(cutlass.{_name(target, step)})"


def _name(dtype: Dtype, step: Stmt | Expr | None = None) -> str:
    if (name := CUTE_DTYPES.get(dtype)) is None:
        raise Refusal.unsupported(f"the {dtype} element type", step.span if step is not None else None)
    return name


def _integer(expr: Expr, operand: Expr) -> bool:
    return all(e.dtype.is_int or e.dtype.kind is Kind.PY_INT for e in (expr, operand))


def _refusal(expr: Expr) -> TargetError:
    if isinstance(expr, Math):
        return Refusal.unsupported(f"the {expr.fn} function", expr.span)  # named by function, not by node type
    if isinstance(expr, Intrinsic) and expr.shape and expr.name.startswith("libm."):
        return Refusal.open(expr)  # a tile function the translator has no call for yet, not a thread-level one
    if isinstance(expr, (*THREAD_LEVEL_EXPRESSIONS, Intrinsic)):
        return Refusal.thread_level(expr)
    return Refusal.open(expr)


def _literal(value: int | float | bool) -> str:
    if isinstance(value, float) and not math.isfinite(value):
        return f"float({str(value)!r})"
    return repr(value)
