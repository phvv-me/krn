"""What Python computes for the compiler, by the operator of the IR.

BINARY: the operators on two whole numbers, where `/` is a floor division as `//` is.
COMPARISONS: those among them that compare two numbers.
UNARY: the operators on one whole number.
WRAPPING: the operators that wrap by their name."""

import operator
from collections.abc import Callable, Mapping

from .ir import Op

COMPARISONS: Mapping[Op, Callable[..., bool]] = {
    Op.LT: operator.lt,
    Op.LE: operator.le,
    Op.GT: operator.gt,
    Op.GE: operator.ge,
    Op.EQ: operator.eq,
    Op.NE: operator.ne,
}
UNARY: Mapping[Op, Callable[[int], int | bool]] = {
    Op.NEG: operator.neg,
    Op.NOT: operator.not_,
    Op.INVERT: operator.invert,
}
WRAPPING: Mapping[Op, Callable[[int, int], int]] = {
    Op.WADD: operator.add,
    Op.WSUB: operator.sub,
    Op.WMUL: operator.mul,
}

BINARY: Mapping[Op, Callable[..., int | bool]] = {
    Op.ADD: operator.add,
    Op.SUB: operator.sub,
    Op.MUL: operator.mul,
    Op.DIV: operator.floordiv,
    Op.MOD: operator.mod,
    Op.AND: operator.and_,
    Op.OR: operator.or_,
    Op.XOR: operator.xor,
    Op.SHL: operator.lshift,
    Op.SHR: operator.rshift,
    **COMPARISONS,
    Op.LAND: lambda a, b: a and b,
    Op.LOR: lambda a, b: a or b,
}
