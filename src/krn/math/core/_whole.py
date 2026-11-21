"""The pieces of a function of an integer whose result is an integer of the same type: the exact value rounded.

A result type that holds few values makes a function short (owner, 2026-11-20: "these cases are chances for
optimizations"). e**n fits an integer type for few n (5 of them for an i8, 22 for an i32, 44 for an i64) and the
logarithm of an integer takes as few values, so each is a list of constants fixed when the kernel is captured, read
by comparisons, and no float is computed. The sine of an integer is -1, 0 or 1 by the place of its angle in a turn,
which is the fraction of x / (2 pi): integer products with the bits of 1 / (2 pi).
"""

from decimal import ROUND_CEILING, ROUND_HALF_EVEN, Decimal, localcontext
from functools import cache

from ..._internals.operation import Services, compose, operation
from ...compiler.checks import limits
from ...compiler.dtypes import INTEGERS, SUB_BYTE_INTEGERS, U1
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Const, Expr, Op, Select
from ...errors import Span
from ...facts.targets import Target
from ...frontend.declarations import intercepted_by_capture
from ...frontend.kernel import kernel
from ...types.numbers.integer import Integer, u64
from ._operand_sets import Shape
from ._scalars_only import _scalars_only

WHOLE = frozenset({*INTEGERS, *SUB_BYTE_INTEGERS})
DIGITS = 60  # decimal digits of the constants: e**44 has 20, so a rounding of one is far from a tie


@cache
def powers(top: int) -> tuple[int, ...]:
    """e**n rounded to the nearest integer, for n = 0, 1 and on while the result is at most `top`."""
    found: list[int] = []
    with localcontext() as context:
        context.prec = DIGITS
        while (power := int(Decimal(len(found)).exp().to_integral_value(ROUND_HALF_EVEN))) <= top:
            found.append(power)
    return tuple(found)


@cache
def steps(top: int) -> tuple[int, ...]:
    """The least integer whose logarithm rounds to k, for k = 1, 2 and on while it is at most `top`: the integer
    just above e**(k - 1/2)."""
    found: list[int] = []
    with localcontext() as context:
        context.prec = DIGITS
        while (step := int((Decimal(len(found)) + Decimal("0.5")).exp().to_integral_value(ROUND_CEILING))) <= top:
            found.append(step)
    return tuple(found)


def _powers_of_e(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """e**x rounded, a constant chosen by x: 0 for an x below zero or past the last one its type holds."""
    _scalars_only("exp of an integer", shape, span)
    x = lower.temporary(operands[0])
    value: Expr = Const(x.dtype, 0, span=span)
    for n, power in enumerate(powers(limits(x.dtype)[1])):
        chosen = BinaryNode(U1, Op.EQ, x, Const(x.dtype, n, span=span), span=span)
        value = Select(x.dtype, chosen, Const(x.dtype, power, span=span), value, span=span)
    return value


def _last_power(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """The largest x whose e**x its type holds."""
    _scalars_only("exp of an integer", shape, span)
    return Const(operands[0].dtype, len(powers(limits(operands[0].dtype)[1])) - 1, span=span)


def _steps_passed(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """ln x rounded, for an x above zero: the count of the steps x has reached."""
    _scalars_only("log of an integer", shape, span)
    x = lower.temporary(operands[0])
    one, zero = Const(x.dtype, 1, span=span), Const(x.dtype, 0, span=span)
    count: Expr = zero
    for step in steps(limits(x.dtype)[1]):
        reached = BinaryNode(U1, Op.GE, x, Const(x.dtype, step, span=span), span=span)
        count = BinaryNode(x.dtype, Op.ADD, count, Select(x.dtype, reached, one, zero, span=span), span=span)
    return count


@compose(_powers_of_e, Target, operands=WHOLE)
@operation
def _exp_whole[I: Integer](x: I) -> I:
    """e**x rounded to the nearest integer, where the type of x holds it; 0 for an x below zero."""
    intercepted_by_capture("krn.math._exp_whole")


@compose(_last_power, Target, operands=WHOLE)
@operation
def _exp_most[I: Integer](x: I) -> I:
    """The largest value of the type of x whose e**x the type holds."""
    intercepted_by_capture("krn.math._exp_most")


@compose(_steps_passed, Target, operands=WHOLE)
@operation
def _log_whole[I: Integer](x: I) -> I:
    """ln x rounded to the nearest integer, for an x above zero."""
    intercepted_by_capture("krn.math._log_whole")


@kernel
def _part_of_a_turn(m: u64, a: u64, b: u64, c: u64, d: u64, e: u64) -> u64:
    """The first 64 bits after the point of m times the number whose bits after the point are a, b, c, d, e, 32 bits
    each, for an m below 2**32: the products are exact in 64 bits and the carries of the 3 low ones are kept."""
    low = (m * c + ((m * d + ((m * e) >> 32)) >> 32)) >> 32
    return ((m * a) << 32) + m * b + low


@kernel
def _turn(m: u64) -> u64:
    """The fraction of a turn that an angle of m radians is past whole turns, as 64 bits after the point.

    m / (2 pi) by the bits of 1 / (2 pi), 192 of them: the low half of m takes the first 160 and the high half,
    which stands for m >> 32 times 2**32, takes the 160 from the 33rd on. It is right to 6 units of the 64th bit."""
    a, b, c = u64(683565275), u64(2475754826), u64(2131351028)
    d, e, f = u64(2102212464), u64(920167782), u64(1326507024)
    return _part_of_a_turn(m & 4294967295, a, b, c, d, e) + _part_of_a_turn(m >> 32, b, c, d, e, f)
