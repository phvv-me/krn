"""The host's reading of a kernel's launch: values defined at the top level from constants, entry scalars and the grid.

    il.launch_extents(kernel, scalars)        # ((blocks...), (threads...)), one to three counts each
    il.evaluate(kernel, workspace.count, scalars)

`scalars` maps a scalar parameter's name (the ABI names: `n`, and `x_n0` for the first extent of a tensor `x`) to its
value. An `argument` constant is a constant in the body, so it needs no entry. A value the host cannot compute (a load,
a pointer, a value inside a region) raises `ValueError` naming the operation: the launch of a kernel is expressed from
what the host knows, so that is a bug in whichever pass built it, never a fallback.
"""

import math
from collections.abc import Mapping

from ...compiler.dtypes import Dtype, Kind
from ...compiler.ir import Fn
from ...compiler.ir import Op as Arith
from . import ops
from .ops import Axis, IndexKind
from .regions import Kernel
from .types import FactType, element
from .values import Value

type Number = int | float


def evaluate(kernel: Kernel, value: Value, scalars: Mapping[str, Number]) -> Number:
    """The number `value` holds when the kernel launches with `scalars`."""
    return _Host(kernel, scalars).value(value)


def launch_extents(kernel: Kernel, scalars: Mapping[str, Number]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The grid (in blocks) and the block (in threads) of a launch with `scalars`."""
    host = _Host(kernel, scalars)
    launch = kernel.launch
    return tuple(int(host.value(v)) for v in launch.grid), tuple(int(host.value(v)) for v in launch.block)


def _wrap(number: Number, dtype: Dtype) -> Number:
    """An integer result modulo the width of its type (two's complement); other types as they are."""
    if not dtype.is_int or dtype.is_py:
        return number
    number = int(number)
    modulus = 1 << dtype.bits
    number %= modulus
    return number - modulus if dtype.kind is Kind.SINT and number >= modulus >> 1 else number


class _Host:
    def __init__(self, kernel: Kernel, scalars: Mapping[str, Number]) -> None:
        self.kernel = kernel
        self.scalars = scalars
        self.defs = {result: op for op in kernel.body.ops for result in op.results}
        self.params = set(kernel.params)
        self.known: dict[Value, Number] = {}
        self.pending: set[Value] = set()

    def value(self, value: Value) -> Number:
        if value in self.known:
            return self.known[value]
        if value in self.pending:
            raise ValueError(f"{self.kernel.name}: {value} depends on itself (a launch extent defined from the grid)")
        self.pending.add(value)
        try:
            number = self.compute(value)
        finally:
            self.pending.discard(value)
        self.known[value] = number
        return number

    def compute(self, value: Value) -> Number:
        if value in self.params:
            try:
                return self.scalars[value.name or ""]
            except KeyError:
                raise ValueError(
                    f"{self.kernel.name}: the launch reads the parameter {value.name!r}, which the host was not given "
                    f"(it has {sorted(self.scalars)}): pass every scalar and tensor extent by its ABI name"
                ) from None
        op = self.defs.get(value)
        if op is None:
            raise ValueError(
                f"{self.kernel.name}: {value} is not defined at the top level of the body: the host cannot compute it"
            )
        return self.op(op, element(value.type) if not isinstance(value.type, FactType) else None)

    def op(self, op: ops.Op, dtype: Dtype | None) -> Number:
        match op:
            case ops.Const():
                if isinstance(op.value, str):
                    raise ValueError(f"{op.head}: {op.value!r} is an enum fact, not a number the host computes with")
                return op.value
            case ops.Unary():
                return self.unary(op, dtype)
            case ops.Binary():
                return self.binary(op, dtype)
            case ops.Select():
                return self.value(op.then) if self.value(op.cond) else self.value(op.other)
            case ops.Cast():
                return self.cast(op, dtype)
            case ops.Index():
                return self.index(op)
            case ops.Math():
                return self.math(op)
            case _:
                raise ValueError(
                    f"{self.kernel.name}: `{op.head}` cannot be computed on the host; a launch extent or a workspace "
                    "count is made of constants, scalar parameters, arithmetic and the grid"
                )

    def unary(self, op: ops.Unary, dtype: Dtype | None) -> Number:
        x = self.value(op.x)
        match op.op:
            case Arith.NEG:
                result = -x
            case Arith.NOT:
                return int(not x)
            case Arith.INVERT:
                result = ~int(x)
            case _:
                raise ValueError(f"{op.head} is not a unary operation")
        return _wrap(result, dtype) if dtype else result

    def binary(self, op: ops.Binary, dtype: Dtype | None) -> Number:
        a, b = self.value(op.lhs), self.value(op.rhs)
        shifted = element(op.lhs.type) if not isinstance(op.lhs.type, FactType) else None
        match op.op:
            case Arith.ADD | Arith.WADD:
                result = a + b
            case Arith.SUB | Arith.WSUB:
                result = a - b
            case Arith.MUL | Arith.WMUL:
                result = a * b
            case Arith.DIV | Arith.MOD:
                if b == 0:
                    raise ValueError(f"{self.kernel.name}: {op.head} by zero while computing the launch")
                integers = isinstance(a, int) and isinstance(b, int) and dtype is not None and dtype.is_int
                result = (
                    (a // b if op.op is Arith.DIV else a % b)
                    if integers
                    else (a / b if op.op is Arith.DIV else math.fmod(a, b))
                )
            case Arith.AND:
                result = int(a) & int(b)
            case Arith.OR:
                result = int(a) | int(b)
            case Arith.XOR:
                result = int(a) ^ int(b)
            case Arith.SHL | Arith.SHR:
                result = self.shift(op, int(a), int(b), shifted)
            case Arith.LT:
                return int(a < b)
            case Arith.LE:
                return int(a <= b)
            case Arith.GT:
                return int(a > b)
            case Arith.GE:
                return int(a >= b)
            case Arith.EQ:
                return int(a == b)
            case Arith.NE:
                return int(a != b)
            case Arith.LAND:
                return int(bool(a) and bool(b))
            case Arith.LOR:
                return int(bool(a) or bool(b))
            case Arith.MUL_OVERFLOWS:
                return int(shifted is not None and _wrap(a * b, shifted) != a * b)
            case _:
                raise ValueError(f"{op.head} is not a binary operation")
        return _wrap(result, dtype) if dtype else result

    @staticmethod
    def shift(op: ops.Binary, value: int, count: int, dtype: Dtype | None) -> int:
        """A count at or past the width gives zero (the sign for a signed `>>`); a negative count is a bug."""
        width = dtype.bits if dtype is not None and dtype.is_int else 64
        if count < 0:
            raise ValueError(f"{op.head} by the negative count {count}")
        if op.op is Arith.SHL:
            return value << count if count < width else 0
        return value >> count if count < width else (-1 if value < 0 else 0)

    def cast(self, op: ops.Cast, dtype: Dtype | None) -> Number:
        x = self.value(op.x)
        if op.kind is ops.CastKind.BITCAST or dtype is None:
            raise ValueError(f"{op.head}: a bitcast is not computed on the host")
        if dtype.is_int:
            return _wrap(int(x), dtype)
        return float(x)

    def index(self, op: ops.Index) -> Number:
        axis = list(Axis).index(op.axis)
        extents = {
            IndexKind.GRID_DIM: self.kernel.launch.grid,
            IndexKind.BLOCK_DIM: self.kernel.launch.block,
        }.get(op.kind)
        if extents is None:
            raise ValueError(f"{op.head} differs between threads, so the host cannot compute it")
        return self.value(extents[axis]) if axis < len(extents) else 1

    def math(self, op: ops.Math) -> Number:
        args = [self.value(a) for a in op.args]
        match op.fn:
            case Fn.MAXIMUM:
                return max(args)
            case Fn.MINIMUM:
                return min(args)
            case Fn.ABS:
                return abs(args[0])
            case Fn.FLOOR:
                return math.floor(args[0])
            case Fn.CEIL:
                return math.ceil(args[0])
            case Fn.TRUNC:
                return math.trunc(args[0])
            case Fn.SQRT:
                return math.sqrt(args[0])
            case _:
                raise ValueError(f"{op.head} {op.fn} is not computed on the host")
