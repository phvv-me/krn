import math
import operator
from collections.abc import Callable, Mapping

from ...compiler.dtypes import Dtype
from ...compiler.ir import Fn
from ...compiler.ir import Op as Arith
from . import ops
from .arithmetic import DIVISIONS, SHIFTS, Arithmetic
from .ops import Axis, IndexKind
from .regions import Kernel
from .values import ConstValue, Value

FUNCTIONS: Mapping[Fn, Callable[..., int | float]] = {
    Fn.ABS: abs,
    Fn.CEIL: math.ceil,
    Fn.FLOOR: math.floor,
    Fn.MAXIMUM: max,
    Fn.MINIMUM: min,
    Fn.SQRT: math.sqrt,
    Fn.TRUNC: math.trunc,
}
ON_FLOATS = {
    Arith.ADD: operator.add,
    Arith.SUB: operator.sub,
    Arith.MUL: operator.mul,
    Arith.DIV: operator.truediv,
    Arith.MOD: math.fmod,
}

type Number = int | float


def evaluate(kernel: Kernel, value: Value, scalars: Mapping[str, Number]) -> Number:
    """The number `value` holds when the kernel launches with `scalars`."""
    return Host(kernel, scalars).value(value)


def launch_extents(kernel: Kernel, scalars: Mapping[str, Number]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The grid (in blocks) and the block (in threads) of a launch with `scalars`."""
    host = Host(kernel, scalars)
    launch = kernel.launch
    return tuple(int(host.value(v)) for v in launch.grid), tuple(int(host.value(v)) for v in launch.block)


class Host:
    """What the values of a kernel are at a launch, each worked out once."""

    def __init__(self, kernel: Kernel, scalars: Mapping[str, Number]) -> None:
        self.kernel = kernel
        self.scalars = scalars
        self.defs = {result: op for op in kernel.body.ops for result in op.results}
        self.params = set(kernel.params)
        self.known: dict[Value, Number] = {}
        self.pending: set[Value] = set()

    def binary(self, op: ops.Binary) -> Number:
        a, b = self.value(op.lhs), self.value(op.rhs)
        if op.op in DIVISIONS and b == 0:
            raise ValueError(f"{self.kernel.name}: {op.head} by zero while computing the launch")
        if op.op in SHIFTS and b < 0:
            raise ValueError(f"{op.head} by the negative count {b}")
        number = Arithmetic.binary(op.op, a, b, op.lhs.type, op.results[0].type)
        if number is None and op.op in ON_FLOATS:
            return ON_FLOATS[op.op](a, b)
        return self.checked(op, number)

    def cast(self, op: ops.Cast) -> Number:
        dtype = op.results[0].type
        if op.kind is ops.CastKind.BITCAST or not isinstance(dtype, Dtype):
            raise ValueError(f"{op.head}: a bitcast is not computed on the host")
        x = self.value(op.x)
        return dtype.wrapped(int(x)) if dtype.is_int else float(x)

    def checked(self, op: ops.Op, number: ConstValue | None) -> Number:
        """`number`, which `op` gives, or a refusal of an operation that the host does not compute."""
        if number is None:
            raise ValueError(
                f"{self.kernel.name}: `{op.head}` cannot be computed on the host; a launch extent or a workspace "
                "count is made of constants, scalar parameters, arithmetic and the grid"
            )
        if isinstance(number, str):
            raise ValueError(f"{op.head}: {number!r} is an enum fact, not a number the host computes with")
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
        return self.op(op)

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
        if op.fn not in FUNCTIONS:
            raise ValueError(f"{op.head} {op.fn} is not computed on the host")
        return FUNCTIONS[op.fn](*map(self.value, op.args))

    def op(self, op: ops.Op) -> Number:
        match op:
            case ops.Const():
                return self.checked(op, op.value)
            case ops.Unary():
                x = self.value(op.x)
                number = Arithmetic.unary(op.op, x, op.results[0].type)
                return -x if number is None and op.op is Arith.NEG else self.checked(op, number)
            case ops.Binary():
                return self.binary(op)
            case ops.Select():
                return self.value(op.then if self.value(op.cond) else op.other)
            case ops.Cast():
                return self.cast(op)
            case ops.Index():
                return self.index(op)
            case ops.Math():
                return self.math(op)
        return self.checked(op, None)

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
