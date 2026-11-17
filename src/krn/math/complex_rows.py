"""The complex rows of `krn.math`: each function that is closed over the complex numbers, written over the two parts.

A complex value has no instruction on any target, so every row here is krn source: it reads `x.real` and `x.imag`,
calls the real functions of `krn.math` on them, and builds its result with `x.dtype(real, imag)`. `krn.math` registers
each row on the real function's own name, so `math.exp(z)` is one call for a float and for a complex `z`, and the
table says which row a type takes. `c64` lowers wherever `f32` does, and `c128` wherever `f64` does.

Branch cuts and special values follow C99 Annex G and Kahan's "Branch Cuts for Complex Elementary Functions" (1987): a
signed zero selects the side of a cut, and the inverse functions are formed from two square roots, so no intermediate
overflows where the result is finite. The hyperbolic functions and their inverses are written out; each circular one is
its hyperbolic twin of the operand turned a quarter (sin x is -i sinh(ix)), so both take their special values from
one place. `+ - * /` are instructions (`_internals/nvvm/complex_parts.py`): the quotient is Smith's, in NumPy's order
of operations.
"""

from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import cfp, fp
from ..types.numbers.integer import u1


@kernel
def _applied[F: fp](part: F, quarter: F, last: F) -> F:
    """`part` times the cube of `quarter` times `last`, for a quarter of 1 or more.

    The factors multiply one at a time outward from the part, so a product overflows only where its own value does.
    A size is given by its fourth root because a part may be as small as the smallest float, which holds a size past
    the square of the largest one."""
    half = quarter * quarter
    return quarter * part * quarter * quarter * last if math.isinf(half) else half * part * (quarter * last)


@kernel
def _scaled[F: fp](size: F, quarter: F, cosine: F, sine: F) -> tuple[F, F]:
    """The parts of `size` times (cosine + i sine), for a size given with its fourth root.

    Where the size overflows and a part does not, the root multiplies that part in steps (`_applied`)."""
    stepped = math.isinf(size) and quarter - quarter == 0.0
    far_cosine, far_sine = _applied(cosine, quarter, quarter), _applied(sine, quarter, quarter)
    return (far_cosine if stepped else size * cosine, far_sine if stepped else size * sine)


@kernel
def _product_with[F: fp](value: F, head: float, tail: float) -> tuple[F, F]:
    """`value` times a constant, as the rounded product and what that rounding lost.

    The constant is a short head plus a tail. The head's product is exact but for one rounding, which a fused
    multiply-add recovers. A zero keeps its sign, and
    a product past the largest float is the infinity itself, with nothing lost."""
    high = value * head
    low = value * tail + math.fma(value, head, -high)
    total = high + low
    held = total - total == 0.0
    return math.copysign(math.where(held, total, high), value), math.where(held, low - (total - high), 0.0)


@kernel
def _direction[F: fp](imag: F, head: float, tail: float) -> tuple[F, F]:
    """The cosine and the sine of `imag` times a constant given as a head plus a tail.

    The angle is the rounded product, and the pair is turned by what the product lost, so the direction is as good as
    the constant: its error is about 2**-42 of the angle in `c64` and 2**-71 in `c128`. An angle past the largest
    float has no direction, and gives a NaN as NumPy's does."""
    angle, lost = _product_with(imag, head, tail)
    cosine, sine = math.cos(angle), math.sin(angle)
    turn, slip = math.cos(lost), math.sin(lost)
    return cosine * turn - sine * slip, sine * turn + cosine * slip


@kernel
def _of_pi_times[F: fp](real: F) -> tuple[F, F]:
    """The sine and the cosine of pi times `real`, exact at its integers and half integers.

    The nearest integer leaves a remainder of at most a half, exactly, and its parity turns the pair, so no target's
    own `sinpi` is read and a large operand costs no digits. The sine of an integer is a zero with the sign of the
    integer, and the cosine of a half integer is +0 (IEEE 754 sinPi and cosPi)."""
    whole = math.rint(real)
    rest = real - whole
    turned, lost = _product_with(rest, 3.140625, 0.0009676535897932385)
    sine = math.sin(turned) + lost * math.cos(turned)
    cosine = math.cos(turned) - lost * math.sin(turned)
    level = real.dtype(0.0) if math.abs(rest) == 0.5 else cosine
    odd = whole * 0.5 != math.floor(whole * 0.5)
    flat = math.copysign(0.0, real)
    return (flat if rest == 0.0 else -sine if odd else sine, -level if odd else level)


@kernel
def _grown[F: fp](spread: F, lost: F, along: F, across: F) -> tuple[F, F]:
    """cosh(spread + lost) times `along`, and sinh(spread + lost) times `across`.

    Where cosh overflows, both are half of e**|spread|, applied in steps (`_applied`), so a product overflows only
    where its own value does. A zero `along` or `across` gives a zero whatever the growth, with the sign of the
    product."""
    size = math.abs(spread)
    side = math.copysign(1.0, spread)
    # toward the side the spread grows on. What a large spread lost is not small, and past 32 either way the size
    # has left every float, so the factor is held there and stays a positive float
    nudge = math.exp(math.fmax(math.fmin(side * lost, 32.0), -32.0))
    quarter = math.exp(size * 0.25)
    far_along = _applied(nudge * along, quarter, quarter * 0.5)
    far_across = _applied(side * nudge * across, quarter, quarter * 0.5)
    near_along = (math.cosh(spread) + lost * math.sinh(spread)) * along
    near_across = (math.sinh(spread) + lost * math.cosh(spread)) * across
    overflowed = math.isinf(math.cosh(spread))
    grown_along = far_along if overflowed else near_along
    grown_across = far_across if overflowed else near_across
    return (along if along == 0.0 else grown_along, across * side if across == 0.0 else grown_across)


@kernel
def _grown_sum[F: fp](spread: F, lost: F, along: F, across: F) -> F:
    """cosh(spread + lost) times `along` plus sinh(spread + lost) times `across`.

    Where cosh overflows, both terms grow by half of e**|spread|, so they are summed first and grown once: 2 terms
    that would overflow one by one give their own sum, or one infinity with its sign."""
    size = math.abs(spread)
    side = math.copysign(1.0, spread)
    joined = along + side * across
    quarter = math.exp(size * 0.25)
    nudge = math.exp(math.fmax(math.fmin(side * lost, 32.0), -32.0))  # held as in `_grown`
    far = _applied(nudge * joined, quarter, quarter * 0.5)
    near_along = (math.cosh(spread) + lost * math.sinh(spread)) * along
    near_across = (math.sinh(spread) + lost * math.cosh(spread)) * across
    overflowed = math.isinf(math.cosh(spread))
    return math.where(overflowed, math.where(joined == 0.0, joined, far), near_along + near_across)


def modulus[C: cfp](x: C):
    """|x|, the length of the two parts.

    No square overflows, and an infinite part wins over a NaN."""
    return math.hypot(x.real, x.imag)


def conjugate[C: cfp](x: C) -> C:
    return x.conj()


def real_part[C: cfp](x: C):
    return x.real


def imaginary_part[C: cfp](x: C):
    return x.imag


def argument[C: cfp](x: C):
    """The angle of x in [-pi, pi].

    A signed zero imaginary part places a negative real x on either side of the negative axis: pi above it, and -pi
    below."""
    return math.atan2(x.imag, x.real)


def without_nan[C: cfp](x: C, value: C) -> C:
    """`value` where either part of x is a NaN, else x."""
    return value if x.real != x.real or x.imag != x.imag else x


def is_nan[C: cfp](x: C) -> u1:
    """True when either part is a NaN."""
    return u1(x.real != x.real or x.imag != x.imag)


def is_infinite[C: cfp](x: C) -> u1:
    """True when either part is infinite, as NumPy reads a complex infinity."""
    return u1(math.isinf(x.real) or math.isinf(x.imag))


def is_finite[C: cfp](x: C) -> u1:
    """True when both parts are finite."""
    return u1(x.real - x.real == 0.0 and x.imag - x.imag == 0.0)


def rounded[C: cfp](x: C) -> C:
    """Each part rounded half to even, as NumPy rounds a complex value."""
    return x.dtype(math.round(x.real), math.round(x.imag))


def squared[C: cfp](x: C) -> C:
    return x * x


def reciprocal[C: cfp](x: C) -> C:
    """1 / x by Smith's method with a unit dividend, in NumPy's order of operations."""
    real, imag = x.real, x.imag
    by_real = math.abs(imag) <= math.abs(real)
    ratio = imag / real if by_real else real / imag
    scale = real + imag * ratio if by_real else real * ratio + imag
    return x.dtype(1.0 / scale if by_real else ratio / scale, -ratio / scale if by_real else -1.0 / scale)


def quotient[C: cfp](x: C, y: C) -> C:
    return x / y


def total[C: cfp](x: C, y: C) -> C:
    return x + y


def difference[C: cfp](x: C, y: C) -> C:
    return x - y


def product[C: cfp](x: C, y: C) -> C:
    return x * y


def unit[C: cfp](x: C) -> C:
    """x / |x|, the point of the unit circle in the direction of x, as NumPy 2 defines the sign.

    Zero stays zero, one infinite part points along its own axis, and two infinite parts have no direction."""
    real, imag = x.real, x.imag
    size = math.hypot(real, imag)
    along = x.dtype(math.copysign(1.0, real), 0.0)
    across = x.dtype(0.0, math.copysign(1.0, imag))
    lost = x.dtype(math.nan, math.nan)
    endless = lost if math.isinf(real) and math.isinf(imag) else along if math.isinf(real) else across
    return x if size == 0.0 else endless if math.isinf(size) else x.dtype(real / size, imag / size)


def square_root[C: cfp](x: C) -> C:
    """The principal square root, cut along the negative real axis.

    The sign of a zero imaginary part selects the side of the cut. Half the sum of |x| and |real| is formed from
    halves, and the parts are scaled by 2**48 below 2**-100 and by 2**-48 above 2**100, so no intermediate overflows
    or underflows where the root is finite and nonzero. The smaller part of the root is the imaginary part of x over
    twice the larger one, divided as given, so it keeps a value below the smallest normal float."""
    largest = math.max(math.abs(x.real), math.abs(x.imag))
    tiny, huge = largest < 7.888609052210118e-31, largest > 1.2676506002282294e30
    up, down = x.real.dtype(281474976710656.0), x.real.dtype(3.552713678800501e-15)
    scale = up if tiny else down if huge else x.real.dtype(1.0)
    unscale = x.real.dtype(5.960464477539063e-08) if tiny else x.real.dtype(16777216.0) if huge else x.real.dtype(1.0)
    real, imag = x.real * scale, x.imag * scale
    size = math.hypot(real, imag)
    root = math.sqrt(math.abs(real) * 0.5 + size * 0.5) * unscale
    other = x.imag / (root + root)
    right = x.dtype(root, other)  # real >= 0
    left = x.dtype(math.abs(other), math.copysign(root, imag))  # real < 0
    regular = right if real >= 0.0 else left
    zero = x.dtype(0.0, x.imag)  # the root of a zero of either sign is +0, and keeps the imaginary zero
    lifted = x.dtype(math.inf, x.imag)  # an infinite imaginary part gives inf +- inf i, whatever the real part
    flat = x.dtype(x.real, math.copysign(0.0, imag)) if real > 0.0 else x.dtype(0.0, math.copysign(math.inf, imag))
    special = lifted if math.isinf(x.imag) else flat if math.isinf(x.real) and imag == imag else regular
    return zero if largest == 0.0 else special


def exponential[C: cfp](x: C) -> C:
    """e**x: e**real turned by imag radians.

    A real x keeps its zero imaginary part and its sign. e**-inf is zero in any direction, and e**+inf in no direction
    is an infinity with a NaN imaginary part."""
    real, imag = x.real, x.imag
    size = math.exp(real)
    turned_real, turned_imag = _scaled(size, math.exp(real * 0.25), math.cos(imag), math.sin(imag))
    undirected = imag - imag != 0.0  # an infinite or NaN angle
    edge = x.dtype(0.0, 0.0) if real < 0.0 else x.dtype(size, imag - imag)
    turned = x.dtype(turned_real, turned_imag)
    return x.dtype(size, imag) if imag == 0.0 else edge if undirected and math.isinf(real) else turned


def exponential_minus_one[C: cfp](x: C) -> C:
    """e**x - 1 without the cancellation near zero.

    The real part is expm1(real) cos(imag) - 2 sin(imag / 2)**2."""
    real, imag = x.real, x.imag
    half_sine = math.sin(imag * 0.5)
    return x.dtype(
        math.expm1(real) * math.cos(imag) - 2.0 * half_sine * half_sine,
        imag if imag == 0.0 else math.exp(real) * math.sin(imag),
    )


def two_to_the[C: cfp](x: C) -> C:
    """2**x: 2**real turned by imag ln 2 radians.

    ln 2 is a 17-bit head plus a tail, so the head's product is exact but for one rounding that a fused multiply-add
    recovers; the angle is the rounded sum, and what the sum lost turns the cosine and the sine (`_direction`)."""
    real, imag = x.real, x.imag
    cosine, sine = _direction(imag, 0.693145751953125, 1.4286068203094173e-06)
    size = math.exp2(real)
    turned_real, turned_imag = _scaled(size, math.exp2(real * 0.25), cosine, sine)
    undirected = imag - imag != 0.0
    edge = x.dtype(0.0, 0.0) if real < 0.0 else x.dtype(size, imag - imag)
    turned = x.dtype(turned_real, turned_imag)
    return x.dtype(size, imag) if imag == 0.0 else edge if undirected and math.isinf(real) else turned


def logarithm[C: cfp](x: C) -> C:
    """The principal logarithm: ln|x| and the angle of x in (-pi, pi], cut along the negative real axis.

    Near the unit circle ln|x| is half of log1p(|x|**2 - 1), formed from the larger part without cancellation in it.
    Above 2**100 the parts are scaled by 2**-48 before their length is taken, and 48 ln 2 is added back, so the length
    of 2 parts near the largest float does not overflow. Below 2**-100 they are scaled by 2**48, so the length of 2
    parts below the smallest normal float is not rounded to their coarse spacing."""
    real, imag = x.real, x.imag
    size = math.hypot(real, imag)
    larger = math.max(math.abs(real), math.abs(imag))
    smaller = math.min(math.abs(real), math.abs(imag))
    near_one = 0.5 * math.log1p((larger - 1.0) * (larger + 1.0) + smaller * smaller)
    scaled = math.log(math.hypot(real * 3.552713678800501e-15, imag * 3.552713678800501e-15)) + 33.27106466687737
    lifted = math.log(math.hypot(real * 281474976710656.0, imag * 281474976710656.0)) - 33.27106466687737
    lone = lifted if larger < 7.888609052210118e-31 else math.log(size)
    far = scaled if larger > 1.2676506002282294e30 and size - size != 0.0 else lone
    return x.dtype(near_one if size > 0.5 and size < 2.0 else far, math.atan2(imag, real))


def logarithm_base_two[C: cfp](x: C) -> C:
    natural = math.log(x)
    return x.dtype(natural.real * 1.4426950408889634, natural.imag * 1.4426950408889634)


def logarithm_base_ten[C: cfp](x: C) -> C:
    natural = math.log(x)
    return x.dtype(natural.real * 0.4342944819032518, natural.imag * 0.4342944819032518)


def logarithm_of_one_plus[C: cfp](x: C) -> C:
    """ln(1 + x) without the rounding of 1 + x for a small x: |1 + x|**2 - 1 is real (2 + real) + imag**2.

    Any other x takes the logarithm of 1 + x, which holds its length in range."""
    real, imag = x.real, x.imag
    small = math.abs(real) < 0.5 and math.abs(imag) < 0.5
    exact = 0.5 * math.log1p(real * (2.0 + real) + imag * imag)
    whole = math.log(x.dtype(real + 1.0, imag))
    return x.dtype(exact if small else whole.real, whole.imag)


def hyperbolic_sine[C: cfp](x: C) -> C:
    """sinh(real) cos(imag) + i cosh(real) sin(imag).

    A real x keeps its zero imaginary part; where the angle is infinite or a NaN, a zero or an infinite real part keeps
    itself (C99 G.6.2.5). Where sinh and cosh overflow and a part does not, half of e**|real| is applied in steps
    (`_applied`)."""
    real, imag = x.real, x.imag
    cosine, sine = math.cos(imag), math.sin(imag)
    size = math.abs(real)
    quarter = math.exp(size * 0.25)
    grown_real, grown_imag = _applied(cosine, quarter, quarter * 0.5), _applied(sine, quarter, quarter * 0.5)
    overflowed = math.isinf(math.cosh(real)) and real - real == 0.0
    plain_real = math.copysign(grown_real, real * cosine) if overflowed else math.sinh(real) * cosine
    plain_imag = grown_imag if overflowed else math.cosh(real) * sine
    undirected = imag - imag != 0.0
    kept = real == 0.0 or math.isinf(real)
    return x.dtype(real if undirected and kept else plain_real, imag if imag == 0.0 else plain_imag)


def hyperbolic_cosine[C: cfp](x: C) -> C:
    """cosh(real) cos(imag) + i sinh(real) sin(imag).

    A real x has a zero imaginary part with the sign of real times imag; where the angle is infinite or a NaN, an
    infinite real part gives an infinity and a zero one a zero imaginary part (C99 G.6.2.4). Where sinh and cosh
    overflow and a part does not, half of e**|real| is applied in steps (`_applied`)."""
    real, imag = x.real, x.imag
    cosine, sine = math.cos(imag), math.sin(imag)
    size = math.abs(real)
    quarter = math.exp(size * 0.25)
    grown_real, grown_imag = _applied(cosine, quarter, quarter * 0.5), _applied(sine, quarter, quarter * 0.5)
    overflowed = math.isinf(math.cosh(real)) and real - real == 0.0
    plain_real = grown_real if overflowed else math.cosh(real) * cosine
    plain_imag = math.copysign(grown_imag, real * sine) if overflowed else math.sinh(real) * sine
    undirected = imag - imag != 0.0
    flat = imag * math.copysign(1.0, real)
    zeroed = math.copysign(0.0, real) if undirected and real == 0.0 else plain_imag
    return x.dtype(size if undirected and math.isinf(real) else plain_real, flat if imag == 0.0 else zeroed)


def hyperbolic_tangent[C: cfp](x: C) -> C:
    """(tanh a + i tan b) / (1 + i tanh a tan b) for x = a + bi.

    1 - tanh(a)**2 is formed as 1 / cosh(a)**2, so the imaginary part keeps its digits where tanh(a) rounds to 1 and
    falls to a signed zero where cosh(a)**2 overflows. An infinite real part gives +-1 and a zero with the sign of
    sin(2b), whatever b is (C99 G.6.2.6)."""
    real, imag = x.real, x.imag
    along, across = math.tanh(real), math.tan(imag)
    spread = math.cosh(real)
    mixed = along * across
    scale = 1.0 + mixed * mixed
    turned = x.dtype(along * (1.0 + across * across) / scale, across / scale / (spread * spread))
    side = across if across == across else imag
    settled = x.dtype(along, math.copysign(0.0, side))
    return x.dtype(along, imag) if imag == 0.0 else settled if math.isinf(real) else turned


def sine[C: cfp](x: C) -> C:
    """sin x is -i sinh(ix)."""
    turned = math.sinh(x.dtype(-x.imag, x.real))
    return x.dtype(turned.imag, -turned.real)


def cosine[C: cfp](x: C) -> C:
    """cos x is cosh(ix)."""
    return math.cosh(x.dtype(-x.imag, x.real))


def tangent[C: cfp](x: C) -> C:
    """tan x is -i tanh(ix)."""
    turned = math.tanh(x.dtype(-x.imag, x.real))
    return x.dtype(turned.imag, -turned.real)


def hyperbolic_arcsine[C: cfp](x: C) -> C:
    """Kahan's form from the roots s1 of 1 + ix and s2 of 1 - ix.

    It is asinh(Im(conj(s1) s2)) + i atan2(imag, Re(s1 s2)). An infinite part gives an infinity with the sign of real
    and the angle of the direction: a quarter of pi on the diagonals, half of pi along the imaginary axis and zero
    along the real one (C99 G.6.2.2)."""
    real, imag = x.real, x.imag
    below = math.sqrt(x.dtype(1.0 + imag, -real))
    above = math.sqrt(x.dtype(1.0 - imag, real))
    finite = x.dtype(
        math.asinh(below.real * above.imag - below.imag * above.real),
        imag if imag == 0.0 else math.atan2(imag, below.real * above.real - below.imag * above.imag),
    )
    upward = 0.7853981633974483 if math.isinf(real) else 1.5707963267948966 + (real - real)
    angle = upward if math.isinf(imag) else imag - imag
    endless = x.dtype(math.copysign(math.inf, real), math.copysign(angle, imag))
    return endless if math.isinf(real) or math.isinf(imag) else finite


def hyperbolic_arccosine[C: cfp](x: C) -> C:
    """Kahan's form from the roots of x - 1 and x + 1: asinh(Re(conj(s1) s2)) + 2i atan2(Im s1, Re s2).

    An infinite part gives +inf and the angle of the direction, from zero along the positive real axis to pi along the
    negative one (C99 G.6.2.1)."""
    real, imag = x.real, x.imag
    below = math.sqrt(x.dtype(real - 1.0, imag))
    above = math.sqrt(x.dtype(real + 1.0, imag))
    finite = x.dtype(
        math.asinh(below.real * above.real + below.imag * above.imag),
        2.0 * math.atan2(below.imag, above.real),
    )
    diagonal = real.dtype(2.356194490192345) if real < 0.0 else real.dtype(0.7853981633974483)
    sideways = (real.dtype(3.141592653589793) if real < 0.0 else real.dtype(0.0)) + (imag - imag)
    upward = diagonal if math.isinf(real) else 1.5707963267948966 + (real - real)
    angle = upward if math.isinf(imag) else sideways
    endless = x.dtype(math.inf, math.copysign(angle, imag))
    upright = x.dtype(imag, real.dtype(1.5707963267948966))  # a zero with a NaN: a NaN size at half of pi
    lone = upright if real == 0.0 and imag != imag else finite
    return endless if math.isinf(real) or math.isinf(imag) else lone


def hyperbolic_arctangent[C: cfp](x: C) -> C:
    """The inverse hyperbolic tangent from one logarithm and one angle, for a = |real| and b = imag.

    The real part is a quarter of log1p(4a / ((1 - a)**2 + b**2)) with the sign of real, and the imaginary part half
    of atan2(2b, (1 - a)(1 + a) - b**2). Where the squares overflow the real part is that of 1 / x, which is what the
    quotient tends to, formed from halves so that a value below the smallest normal float is kept. An infinite part
    gives a zero with the sign of real and half of pi with the sign of imag (C99 G.6.2.3)."""
    real, imag = x.real, x.imag
    size = math.abs(real)
    gap = (1.0 - size) * (1.0 - size) + imag * imag
    by_real = math.abs(imag) <= size
    ratio = imag / real if by_real else real / imag
    # Re(1 / x) by Smith, with the divisor halved: twice the largest float is no float
    far = 0.5 / (real * 0.5 + imag * ratio * 0.5) if by_real else ratio * 0.5 / (real * ratio * 0.5 + imag * 0.5)
    # beside the branch point the squares of the gap underflow, and the logarithm of the quotient is that of its parts
    beside = 0.25 * (math.log(4.0 * size) - 2.0 * math.log(math.hypot(1.0 - size, imag)))
    near = math.copysign(beside if gap < 7.888609052210118e-31 else 0.25 * math.log1p(4.0 * size / gap), real)
    angle = 0.5 * math.atan2(imag + imag, (1.0 - size) * (1.0 + size) - imag * imag)
    upright = 1.5707963267948966 if imag == imag else imag
    # where the squares overflow the angle has reached its limit, a quarter turn on the side of imag
    finite = x.dtype(
        real if real == 0.0 else far if math.isinf(gap) else near,
        math.copysign(upright, imag) if math.isinf(gap) else angle,
    )
    endless = x.dtype(math.copysign(0.0, real), math.copysign(upright, imag))
    return endless if math.isinf(real) or math.isinf(imag) else finite


def arcsine[C: cfp](x: C) -> C:
    """asin x is -i asinh(ix)."""
    turned = math.asinh(x.dtype(-x.imag, x.real))
    return x.dtype(turned.imag, -turned.real)


def arccosine[C: cfp](x: C) -> C:
    """acos x from acosh x, which is i acos x on one side of the real axis and -i acos x on the other.

    The real part is the angle of acosh x without its sign, and the imaginary part the size of acosh x with the sign
    opposite to imag."""
    turned = math.acosh(x)
    return x.dtype(math.abs(turned.imag), math.copysign(turned.real, -x.imag))


def arctangent[C: cfp](x: C) -> C:
    """atan x is -i atanh(ix)."""
    turned = math.atanh(x.dtype(-x.imag, x.real))
    return x.dtype(turned.imag, -turned.real)


def power[C: cfp](x: C, y: C) -> C:
    """x**y as e**(y ln x).

    A zero exponent gives 1 for every x, and a zero base gives 0 under an exponent with a positive real part and a NaN
    under any other."""
    general = math.exp(y * math.log(x))
    nothing = x.dtype(0.0, 0.0) if y.real > 0.0 else x.dtype(math.nan, math.nan)
    base_zero = x.real == 0.0 and x.imag == 0.0
    return x.dtype(1.0, 0.0) if y.real == 0.0 and y.imag == 0.0 else nothing if base_zero else general


def ten_to_the[C: cfp](x: C) -> C:
    """10**x: 10**real turned by imag ln 10 radians, as `two_to_the` turns 2**real."""
    real, imag = x.real, x.imag
    cosine, sine = _direction(imag, 2.302581787109375, 3.305884670684018e-06)
    size = math.exp10(real)
    turned_real, turned_imag = _scaled(size, math.exp10(real * 0.25), cosine, sine)
    undirected = imag - imag != 0.0
    edge = x.dtype(0.0, 0.0) if real < 0.0 else x.dtype(size, imag - imag)
    turned = x.dtype(turned_real, turned_imag)
    return x.dtype(size, imag) if imag == 0.0 else edge if undirected and math.isinf(real) else turned


def sine_of_pi_times[C: cfp](x: C) -> C:
    """sin(pi x): sinpi(real) cosh(pi imag) + i cospi(real) sinh(pi imag).

    The sine and the cosine of pi times the real part are exact at its zeros (`_of_pi_times`), and pi times the
    imaginary part keeps what its rounding lost. A real x has a zero imaginary part with the sign of cospi(real) times
    imag."""
    spread, lost = _product_with(x.imag, 3.140625, 0.0009676535897932385)
    sine, cosine = _of_pi_times(x.real)
    real, imag = _grown(spread, lost, sine, cosine)
    return x.dtype(real, math.copysign(x.imag, x.imag * cosine) if x.imag == 0.0 else imag)


def cosine_of_pi_times[C: cfp](x: C) -> C:
    """cos(pi x), formed as `sine_of_pi_times` forms the sine.

    It is cospi(real) cosh(pi imag) - i sinpi(real) sinh(pi imag). A real x has a zero imaginary part with the sign
    opposite to sinpi(real) times imag."""
    spread, lost = _product_with(x.imag, 3.140625, 0.0009676535897932385)
    sine, cosine = _of_pi_times(x.real)
    real, imag = _grown(spread, lost, cosine, sine)
    return x.dtype(real, -math.copysign(x.imag, x.imag * sine) if x.imag == 0.0 else -imag)


def tangent_of_pi_times[C: cfp](x: C) -> C:
    """tan(pi x) from T = tan(pi real) and H = tanh(pi imag).

    It is (T (1 - H**2) + i H (1 + T**2)) / (1 + T**2 H**2). 1 - H**2 is formed as 1 / cosh**2, so the real part
    keeps its digits where H rounds to 1. At a half integer real part T is infinite, and the value is i / H beside a
    zero with the sign of real. A real x gives tanpi(real) and keeps its zero imaginary part."""
    spread, lost = _product_with(x.imag, 3.140625, 0.0009676535897932385)
    sine, cosine = _of_pi_times(x.real)
    along = sine / cosine
    grown = math.cosh(spread)
    across = math.tanh(spread) + lost / (grown * grown)
    scale = 1.0 + along * along * across * across
    # divided by cosh twice: its square overflows where the quotient is still a float
    turned = x.dtype(along / grown / grown / scale, across * (1.0 + along * along) / scale)
    upright = x.dtype(math.copysign(0.0, x.real), 1.0 / across)
    return x.dtype(along, x.imag) if x.imag == 0.0 else upright if math.isinf(along) else turned


def cardinal_sine[C: cfp](x: C) -> C:
    """sin(pi x) / (pi x), and 1 at zero.

    The parts of 1 / (pi x) multiply the sine and the cosine, and the 2 terms of each part are summed before the
    growth of the imaginary direction is applied (`_grown_sum`), so the quotient overflows only where its own value
    does. 1 / (pi x) is 1 / x over pi, since pi x leaves the range before x does. Below 2**-16 the value is
    1 - (pi x)**2 / 6, since 1 / x overflows beside zero."""
    spread, lost = _product_with(x.imag, 3.140625, 0.0009676535897932385)
    whole = math.recip(x)
    inverse = x.dtype(whole.real * 0.3183098861837907, whole.imag * 0.3183098861837907)
    sine, cosine = _of_pi_times(x.real)
    real = _grown_sum(spread, lost, sine * inverse.real, -(cosine * inverse.imag))
    imag = _grown_sum(spread, lost, sine * inverse.imag, cosine * inverse.real)
    one = x.dtype(1.0, 0.0)
    close = math.abs(x.real) < 1.52587890625e-05 and math.abs(x.imag) < 1.52587890625e-05
    series = x.dtype(
        1.0 - (x.real - x.imag) * (x.real + x.imag) * 1.6449340668482264, x.real * x.imag * -3.289868133696453
    )
    far = x.dtype(real, imag)
    return one if x.real == 0.0 and x.imag == 0.0 else series if close else far


def in_radians[C: cfp](x: C) -> C:
    return x.dtype(x.real * 0.017453292519943295, x.imag * 0.017453292519943295)


def in_degrees[C: cfp](x: C) -> C:
    return x.dtype(x.real * 57.29577951308232, x.imag * 57.29577951308232)


def reciprocal_root[C: cfp](x: C) -> C:
    """1 over the principal square root, and a zero where the root is infinite."""
    root = math.sqrt(x)
    endless = math.isinf(root.real) or math.isinf(root.imag)
    nothing = x.dtype(math.copysign(0.0, root.real), -math.copysign(0.0, root.imag))
    inverse = math.recip(root)
    return nothing if endless else inverse


def cosine_minus_one[C: cfp](x: C) -> C:
    """cos x - 1 without the cancellation near zero.

    Up to an imaginary part of 1 the real part is cosm1(real) cosh(imag) + 2 sinh(imag / 2)**2, and the imaginary part
    -sin(real) sinh(imag). Past it cosh is at least 1.5, and the value is the cosine less 1."""
    real, imag = x.real, x.imag
    half = math.sinh(imag * 0.5)
    near = x.dtype(math.cosm1(real) * math.cosh(imag) + 2.0 * half * half, -math.sin(real) * math.sinh(imag))
    whole = math.cos(x)
    return x.dtype(whole.real - 1.0, whole.imag) if math.abs(imag) > 1.0 else near


def times_logarithm[C: cfp](x: C, y: C) -> C:
    """x ln y, and zero where x is zero, whatever y is."""
    return x.dtype(0.0, 0.0) if x.real == 0.0 and x.imag == 0.0 else x * math.log(y)


def times_logarithm_of_one_plus[C: cfp](x: C, y: C) -> C:
    """x ln(1 + y), and zero where x is zero, whatever y is."""
    return x.dtype(0.0, 0.0) if x.real == 0.0 and x.imag == 0.0 else x * math.log1p(y)


def fused_product[C: cfp](a: C, b: C, c: C) -> C:
    """a * b + c, each part rounded as the 2 operators round it.

    A complex product has no single rounding to fuse."""
    return a * b + c


def sine_and_cosine[C: cfp](x: C) -> tuple[C, C]:
    return math.sin(x), math.cos(x)


def sine_and_cosine_of_pi_times[C: cfp](x: C) -> tuple[C, C]:
    return math.sinpi(x), math.cospi(x)
