import operator
from collections.abc import Mapping

from ...compiler.dtypes import Dtype
from ...compiler.ir import Op as Arith
from . import ops
from .arithmetic import DIVISIONS, Arithmetic
from .regions import Kernel
from .values import ConstValue, Value

ON_FLOATS = {Arith.ADD: operator.add, Arith.SUB: operator.sub, Arith.MUL: operator.mul, Arith.DIV: operator.truediv}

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
    """What the values that count the blocks, the threads and the workspaces of a kernel are at a launch: constants,
    scalar parameters and arithmetic on them, each worked out once."""

    def __init__(self, kernel: Kernel, scalars: Mapping[str, Number]) -> None:
        self.kernel = kernel
        self.defs = {result: op for op in kernel.body.ops for result in op.results}
        self.known = {
            each: scalars[each.name] for each in kernel.params if each.name is not None and each.name in scalars
        }

    def binary(self, op: ops.Binary) -> ConstValue | None:
        a, b = self.value(op.lhs), self.value(op.rhs)
        if op.op in DIVISIONS and b == 0:
            raise ValueError(f"{self.kernel.name}: {op.head} by zero while computing the launch")
        number = Arithmetic.binary(op.op, a, b, op.lhs.type, op.results[0].type)
        return ON_FLOATS[op.op](a, b) if number is None and op.op in ON_FLOATS else number

    def compute(self, value: Value) -> ConstValue | None:
        match self.defs.get(value):
            case ops.Const(value=number):
                return number
            case ops.Binary() as op:
                return self.binary(op)
            case ops.Select(cond=cond, then=then, other=other):
                return self.value(then if self.value(cond) else other)
            case ops.Cast(x=x, kind=kind, results=(result,)) if kind is not ops.CastKind.BITCAST:
                dtype, number = result.type, self.value(x)
                assert isinstance(dtype, Dtype), "a launch counts in scalars"
                return dtype.wrapped(int(number)) if dtype.is_int else float(number)
        return None

    def value(self, value: Value) -> Number:
        if value not in self.known:
            number = self.compute(value)
            if number is None or isinstance(number, str):
                raise ValueError(f"{self.kernel.name}: the host cannot compute {value}, which counts the launch")
            self.known[value] = number
        return self.known[value]
