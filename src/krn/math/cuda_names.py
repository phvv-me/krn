"""The float functions of the CUDA Math API that `krn.math` lacked: the positive difference, the reciprocal cube root
and reciprocal hypotenuse, the Euclidean length of three and four values with its reciprocals, and the sine and cosine
of pi times an operand as a pair. Each is krn source over the functions of `krn.math` it names, so it lowers on every
target those lower on. The length of a whole array, CUDA's `norm` and `rnorm`, is the tile reduction `x.norm()`."""

from .. import math
from .._internals.forms import Binary, Pair, Unary
from .._internals.operation import operation
from ..frontend.kernel import kernel
from ..types.numbers.floating import fp


@Binary
@operation
def fdim[F: fp](x: F, y: F) -> F:
    """The positive difference: x - y where x is above y, and +0 where it is not; a NaN operand gives NaN."""
    return math.where(x > y, x - y, math.where(x <= y, 0.0, x + y))


@Unary
@operation
def rcbrt[F: fp](x: F) -> F:
    """The reciprocal of the cube root of x, with the sign of x: a zero gives an infinity and an infinity a zero."""
    return 1.0 / math.cbrt(x)


@Binary
@operation
def rhypot[F: fp](x: F, y: F) -> F:
    """The reciprocal of sqrt(x * x + y * y), formed without overflow or underflow of the squares."""
    return 1.0 / math.hypot(x, y)


@kernel
def _length[F: fp](largest: F, total: F, plain: F) -> F:
    """The length of values from their largest size and their scaled squares.

    `total` is the sum of the squares, each divided by `largest` squared. Where the largest size is zero the length is
    `plain`, the sum of the sizes: zero for zeros, and a NaN beside a NaN, which the largest size passes over."""
    return plain if largest == 0.0 else largest * math.sqrt(total)


@operation
def norm3d[F: fp](a: F, b: F, c: F) -> F:
    """The Euclidean length sqrt(a * a + b * b + c * c).

    The operands are scaled by the largest size, so no square overflows or underflows. An infinite operand gives
    infinity, even beside a NaN."""
    x, y, z = math.abs(a), math.abs(b), math.abs(c)
    largest = math.fmax(math.fmax(x, y), z)
    endless = math.isinf(x) or math.isinf(y) or math.isinf(z)
    p, q, r = x / largest, y / largest, z / largest
    return math.where(endless, math.inf, _length(largest, p * p + q * q + r * r, x + y + z))


@operation
def norm4d[F: fp](a: F, b: F, c: F, d: F) -> F:
    """The Euclidean length of four values, scaled as `norm3d` scales three."""
    x, y, z, w = math.abs(a), math.abs(b), math.abs(c), math.abs(d)
    largest = math.fmax(math.fmax(x, y), math.fmax(z, w))
    endless = math.isinf(x) or math.isinf(y) or math.isinf(z) or math.isinf(w)
    p, q, r, s = x / largest, y / largest, z / largest, w / largest
    total = p * p + q * q + r * r + s * s
    return math.where(endless, math.inf, _length(largest, total, x + y + z + w))


@operation
def rnorm3d[F: fp](a: F, b: F, c: F) -> F:
    """The reciprocal of `norm3d(a, b, c)`."""
    return 1.0 / norm3d(a, b, c)


@operation
def rnorm4d[F: fp](a: F, b: F, c: F, d: F) -> F:
    """The reciprocal of `norm4d(a, b, c, d)`."""
    return 1.0 / norm4d(a, b, c, d)


@Pair
@operation
def sincospi[F: fp](x: F) -> tuple[F, F]:
    """The sine and the cosine of pi times x, as the pair (sinpi(x), cospi(x))."""
    return math.sinpi(x), math.cospi(x)
