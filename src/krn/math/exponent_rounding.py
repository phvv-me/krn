"""The exponent of a float and the integer nearest to it, as C's logb, ilogb, llrint and llround give them, as plain krn
code over `frexp` and `trunc`. Each splits x into its whole part and an exact fraction first, so the fraction is never
rounded and the tie cases are decided exactly."""

from krn import math
from krn._internals.operation import operation
from krn.types import i32
from krn.types.numbers.floating import fp
from krn.types.numbers.integer import i64


@operation
def ilogb[F: fp](x: F) -> i32:
    """The unbiased exponent of x as an integer: floor(log2 |x|) for a finite nonzero x. Zero gives INT_MIN, and
    infinity and NaN give INT_MAX, the glibc values, since C leaves them to the implementation."""
    _, exponent = math.frexp(x)
    low = exponent * 0 - 2147483647 - 1
    high = exponent * 0 + 2147483647
    return math.where(x == 0.0, low, math.where(math.isfinite(x), exponent - 1, high))


@operation
def logb[F: fp](x: F) -> F:
    """The unbiased exponent of x as a float: floor(log2 |x|). Zero gives minus infinity, infinity gives infinity and
    NaN gives NaN, as C's logb does."""
    _, exponent = math.frexp(x)
    return math.where(x == 0.0, x * 0.0 - math.inf, math.where(math.isfinite(x), (exponent - 1).to(x.dtype), x * x))


@operation
def llrint[F: fp](x: F) -> i64:
    """x rounded to the nearest integer, ties to even, as an i64: C's llrint. The value is exact while |x| is below
    2**63; beyond that range C leaves the result unspecified."""
    whole = math.trunc(x)
    frac = x - whole
    sign = math.where(x < 0.0, x * 0.0 - 1.0, x * 0.0 + 1.0)
    odd = whole - 2.0 * math.floor(whole * 0.5) != 0.0
    step = math.where(
        math.abs(frac) > 0.5, sign, math.where(math.abs(frac) < 0.5, x * 0.0, math.where(odd, sign, x * 0.0))
    )
    return (whole + step).to(i64)


@operation
def llround[F: fp](x: F) -> i64:
    """x rounded to the nearest integer, ties away from zero, as an i64: C's llround. The value is exact while |x| is
    below 2**63; beyond that range C leaves the result unspecified."""
    whole = math.trunc(x)
    frac = x - whole
    sign = math.where(x < 0.0, x * 0.0 - 1.0, x * 0.0 + 1.0)
    return (whole + math.where(math.abs(frac) >= 0.5, sign, x * 0.0)).to(i64)
