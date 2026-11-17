"""NumPy's elementwise names that krn.math lacked: the sign, the sign-bit and infinity predicates, the NaN-aware
log-sum-exp pair, heaviside, the angle conversions and float_power. Each is composed from the krn.math functions it
names; the functions take float operands except where an integer form is stated."""

from krn import math
from krn._internals.forms import Analytic, Binary, Folded, Modulus, Pair, Predicate, Quotient, Scaled, Unary
from krn._internals.operation import operation
from krn.frontend.tensor import Tensor
from krn.frontend.tile import Tile
from krn.types.numbers.integer import u1

from ..types import ℝ, ℤ, i32
from ..types.numbers.floating import fp


@Folded
@operation
def sign[X: ℝ](
    x: X | Tile[X] | Tensor[X] | float | int,
) -> X | Tile[X] | Tensor[X] | float | int:
    """-1, 0 or 1 with the sign of x; a NaN passes through, and a signed zero gives that zero. Integers take the same
    three values in their own type."""
    return math.where(x > 0, 1, math.where(x < 0, -1, x))


@Analytic
@operation
def square[X: ℝ](x: X | Tile[X] | Tensor[X]) -> X | Tile[X] | Tensor[X]:
    """x * x in the operand's type: an integer wraps as its multiply does, and a float rounds once."""
    return x * x


@Predicate
@operation
def isinf[F: fp](x: F) -> u1:
    """True for an infinite x, of either sign; a NaN is not infinite."""
    return u1(x - x != 0.0 and x == x)  # x - x is NaN for an infinity, and 0 for every finite x


@Predicate
@operation
def signbit[F: fp](x: F) -> u1:
    """True when the sign bit of x is set: a negative number, -0.0, and a NaN with its sign bit set."""
    return u1(math.copysign(1.0, x) < 0.0)


@Unary
@operation
def spacing[F: fp](x: F) -> F:
    """The gap from |x| to the next float away from zero, negated when x < 0 (so -0.0 counts as non-negative, as in
    NumPy's spacing): the largest finite x gives infinity, since its next float is one. An infinite or NaN x gives
    NaN. A subnormal result is flushed to zero where the target flushes float32 subnormals (Apple)."""
    magnitude = math.abs(x)
    gap = math.nextafter(magnitude, math.inf) - magnitude
    return math.where(x - x == 0.0, math.where(x < 0.0, -gap, gap), x - x)  # x - x is 0 for each finite x, else NaN


@Binary
@operation
def heaviside[F: fp](x: F, h0: F) -> F:
    """The step function: 0 below zero, 1 above it, and h0 at zero; a NaN x gives NaN."""
    return math.where(x < 0.0, 0.0, math.where(x > 0.0, 1.0, math.where(x == 0.0, h0, x)))


@Analytic
@operation
def deg2rad[F: fp](x: F) -> F:
    """Radians of x degrees: x times pi over 180, rounded once in x's type."""
    return x * 0.017453292519943295


@Analytic
@operation
def rad2deg[F: fp](x: F) -> F:
    """Degrees of x radians: x times 180 over pi, rounded once in x's type."""
    return x * 57.29577951308232


radians = deg2rad
degrees = rad2deg


@Binary
@operation
def logaddexp[F: fp](x: F, y: F) -> F:
    """log(e**x + e**y) without overflow: the larger operand plus log1p of e to the minus gap. Two infinities of one
    sign give that infinity, and a NaN operand gives NaN."""
    gap = x - y
    return math.where(
        gap > 0.0, x + math.log1p(math.exp(-gap)), math.where(gap <= 0.0, y + math.log1p(math.exp(gap)), x + y)
    )


@Binary
@operation
def logaddexp2[F: fp](x: F, y: F) -> F:
    """log2(2**x + 2**y) without overflow, the base-two form of logaddexp: the larger operand plus log1p of two to the
    minus gap, over ln 2."""
    gap = x - y
    return math.where(
        gap > 0.0,
        x + math.log1p(math.exp2(-gap)) * 1.4426950408889634,
        math.where(gap <= 0.0, y + math.log1p(math.exp2(gap)) * 1.4426950408889634, x + y),
    )


@Quotient
@operation
def float_power[F: fp](x: F, y: F) -> F:
    """x to the power y in the operands' float type. NumPy's float_power computes in float64 for every input; krn keeps
    the operand type, so an f64 result on a target without f64 is refused by name rather than emulated."""
    return math.pow(x, y)


@Folded
@operation
def conj[X: ℝ](
    x: X | Tile[X] | Tensor[X] | float | int,
) -> X | Tile[X] | Tensor[X] | float | int:
    """The complex conjugate of a real operand, which is the operand itself."""
    return x


conjugate = conj


@Modulus
@operation
def real[F: fp](x: F) -> F:
    """The real part of x, a float of the type of the parts: a real operand is its own real part."""
    return x


@Modulus
@operation
def imag[F: fp](x: F) -> F:
    """The imaginary part of x, a float of the type of the parts: a real operand has a zero one."""
    return x.dtype(0.0)


@Modulus
@operation
def angle[F: fp](x: F) -> F:
    """The angle of x from the positive real axis, in radians in (-pi, pi].

    A real operand gives 0 where it is positive and pi where it is negative, a zero taking the side of its sign, as
    `atan2(0, x)` does. A complex one gives `atan2(imag, real)`."""
    return math.atan2(x.dtype(0.0), x)


@Pair
@operation
def modf[F: fp](x: F) -> tuple[F, F]:
    """The fractional and whole parts of x, as (fraction, whole), both with x's sign. An infinite x has a zero fraction
    and a NaN gives NaN in both parts."""
    whole = math.trunc(x)
    fraction = math.where(x - x == 0.0, x - whole, math.copysign(0.0, x))  # finite x, else an infinity's zero fraction
    return math.where(x != x, x, fraction), math.where(x != x, x, whole)


@Scaled
@operation
def frexp[F: fp](x: F) -> tuple[F, i32]:
    """The mantissa and exponent of x, as (m, e) with x = m * 2**e and 0.5 <= |m| < 1. Zero, infinity and NaN return
    themselves with exponent 0. A subnormal x is scaled by 2**100 first, which is exact, so every finite x is split
    exactly; the exponent comes from log2, corrected by one step where log2 rounds across a power of two. Apple flushes
    float32 subnormal operands, so there a subnormal x returns (x, 0)."""
    magnitude = math.abs(x)
    unit = math.copysign(1.0, magnitude)  # 1.0 in x's type: a literal alone has no dtype in a kernel
    tiny = magnitude < 7.888609052210118e-31  # 2**-100
    a = math.where(tiny, magnitude * 1.2676506002282294e30, magnitude)  # 2**100 scales a subnormal exactly
    good = a > 0.0 and a < math.inf
    held = math.where(good, a, unit)
    estimate = math.floor(math.log2(held)) + unit
    probe = math.ldexp(held, -estimate.to(i32))
    correction = math.where(probe >= 1.0, unit, math.where(probe < 0.5, -unit, unit - unit))
    exponent = math.where(good, estimate + correction, unit - unit)
    m = math.ldexp(held, -exponent.to(i32))
    bias = math.where(tiny, unit * 100.0, unit - unit)
    return math.where(good, math.copysign(m, x), x), math.where(good, exponent - bias, unit - unit).to(i32)


@Pair
@operation
def sincos[F: fp](x: F) -> tuple[F, F]:
    """The sine and cosine of x in radians, as (sin(x), cos(x)); each follows its own function's accuracy."""
    return math.sin(x), math.cos(x)


@Binary
@operation
def gcd[I: ℤ](a: I, b: I) -> I:
    """Greatest common divisor of |a| and |b| by Euclid's algorithm, of each element of a tile; gcd(0, 0) is 0. The
    loop has a fixed count of 96 passes, more than the steps any 64-bit pair needs, and a finished pair holds its
    value."""
    x = math.abs(a) + 0 * b  # each takes the shape of both, so a tile beside a scalar is a tile from the start
    y = math.abs(b) + 0 * a
    for _ in range(96):
        done = y == 0
        r = x % math.where(done, 1, y)
        x = math.where(done, x, y)
        y = math.where(done, 0, r)
    return math.abs(x)  # the least value of a signed type is its own negation, and leaves a remainder of either sign


@Binary
@operation
def lcm[I: ℤ](a: I, b: I) -> I:
    """Least common multiple of |a| and |b|, zero when either is zero, as NumPy gives it. A scalar form, as gcd."""
    divisor = gcd(a, b)
    return math.abs(a // math.where(divisor == 0, 1, divisor) * b)


@Binary
@operation
def fmax[F: fp](x: F, y: F) -> F:
    """The larger of x and y, where a NaN operand gives way to the other one (IEEE maxNum, as NVIDIA's fmaxf): NaN only
    when both are NaN. Signed zeros compare as NumPy's fmax does, so fmax(-0.0, 0.0) is -0.0."""
    return math.where(x != x, y, math.where(y != y, x, math.where(x >= y, x, y)))


@Binary
@operation
def fmin[F: fp](x: F, y: F) -> F:
    """The smaller of x and y, where a NaN operand gives way to the other one (IEEE minNum, as NVIDIA's fminf): NaN only
    when both are NaN. Signed zeros compare as NumPy's fmin does, so fmin(-0.0, 0.0) is -0.0."""
    return math.where(x != x, y, math.where(y != y, x, math.where(x <= y, x, y)))
