from .. import math
from ..frontend.kernel import kernel
from ..types.numbers.floating import cfp, fp
from ..types.numbers.integer import u1


@kernel
def _applied[F: fp](part: F, quarter: F, last: F) -> F:
    """`part` times the cube of `quarter` times `last`, for a quarter of 1 or more."""
    half = quarter * quarter
    return quarter * part * quarter * quarter * last if math.isinf(half) else half * part * (quarter * last)


@kernel
def _scaled[F: fp](size: F, quarter: F, cosine: F, sine: F) -> tuple[F, F]:
    """The parts of `size` times (cosine + i sine), for a size given with its fourth root."""
    stepped = math.isinf(size) and quarter - quarter == 0.0
    far_cosine, far_sine = _applied(cosine, quarter, quarter), _applied(sine, quarter, quarter)
    return (far_cosine if stepped else size * cosine, far_sine if stepped else size * sine)


@kernel
def _product_with[F: fp](value: F, head: float, tail: float) -> tuple[F, F]:
    """`value` times a constant, as the rounded product and what that rounding lost."""
    high = value * head
    low = value * tail + math.fma(value, head, -high)
    total = high + low
    held = total - total == 0.0
    return math.copysign(total if held else high, value), math.where(held, low - (total - high), 0.0)


@kernel
def _direction[F: fp](imag: F, head: float, tail: float) -> tuple[F, F]:
    """The cosine and the sine of `imag` times a constant given as a head plus a tail."""
    angle, lost = _product_with(imag, head, tail)
    cosine, sine = math.cos(angle), math.sin(angle)
    turn, slip = math.cos(lost), math.sin(lost)
    return cosine * turn - sine * slip, sine * turn + cosine * slip


@kernel
def _of_pi_times[F: fp](real: F) -> tuple[F, F]:
    """The sine and the cosine of pi times `real`, exact at its integers and half integers."""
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
    """cosh(spread + lost) times `along`, and sinh(spread + lost) times `across`."""
    size = math.abs(spread)
    side = math.copysign(1.0, spread)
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
    """cosh(spread + lost) times `along` plus sinh(spread + lost) times `across`."""
    size = math.abs(spread)
    side = math.copysign(1.0, spread)
    joined = along + side * across
    quarter = math.exp(size * 0.25)
    nudge = math.exp(math.fmax(math.fmin(side * lost, 32.0), -32.0))
    far = _applied(nudge * joined, quarter, quarter * 0.5)
    near_along = (math.cosh(spread) + lost * math.sinh(spread)) * along
    near_across = (math.sinh(spread) + lost * math.cosh(spread)) * across
    overflowed = math.isinf(math.cosh(spread))
    return (joined if joined == 0.0 else far) if overflowed else near_along + near_across


def modulus[C: cfp](x: C):
    """|x|, the length of the two parts."""
    return math.hypot(x.real, x.imag)


def conjugate[C: cfp](x: C) -> C:
    return x.dtype(x.real, -x.imag)


def real_part[C: cfp](x: C):
    return x.real


def imaginary_part[C: cfp](x: C):
    return x.imag


def argument[C: cfp](x: C):
    """The angle of x in [-pi, pi]."""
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
    """x / |x|, the point of the unit circle in the direction of x, as NumPy 2 defines the sign."""
    real, imag = x.real, x.imag
    size = math.hypot(real, imag)
    along = x.dtype(math.copysign(1.0, real), 0.0)
    across = x.dtype(0.0, math.copysign(1.0, imag))
    lost = x.dtype(math.nan, math.nan)
    endless = lost if math.isinf(real) and math.isinf(imag) else along if math.isinf(real) else across
    return x if size == 0.0 else endless if math.isinf(size) else x.dtype(real / size, imag / size)


def exponential_minus_one[C: cfp](x: C) -> C:
    """e**x - 1 without the cancellation near zero."""
    real, imag = x.real, x.imag
    half_sine = math.sin(imag * 0.5)
    return x.dtype(
        math.expm1(real) * math.cos(imag) - 2.0 * half_sine * half_sine,
        imag if imag == 0.0 else math.exp(real) * math.sin(imag),
    )


def two_to_the[C: cfp](x: C) -> C:
    """2**x: 2**real turned by imag ln 2 radians."""
    real, imag = x.real, x.imag
    cosine, sine = _direction(imag, 0.693145751953125, 1.4286068203094173e-06)
    size = math.exp2(real)
    turned_real, turned_imag = _scaled(size, math.exp2(real * 0.25), cosine, sine)
    undirected = imag - imag != 0.0
    edge = x.dtype(0.0, 0.0) if real < 0.0 else x.dtype(size, imag - imag)
    turned = x.dtype(turned_real, turned_imag)
    return x.dtype(size, imag) if imag == 0.0 else edge if undirected and math.isinf(real) else turned


def logarithm_base_two[C: cfp](x: C) -> C:
    natural = math.log(x)
    return x.dtype(natural.real * 1.4426950408889634, natural.imag * 1.4426950408889634)


def logarithm_base_ten[C: cfp](x: C) -> C:
    natural = math.log(x)
    return x.dtype(natural.real * 0.4342944819032518, natural.imag * 0.4342944819032518)


def logarithm_of_one_plus[C: cfp](x: C) -> C:
    """ln(1 + x) without the rounding of 1 + x for a small x: |1 + x|**2 - 1 is real (2 + real) + imag**2."""
    real, imag = x.real, x.imag
    small = math.abs(real) < 0.5 and math.abs(imag) < 0.5
    exact = 0.5 * math.log1p(real * (2.0 + real) + imag * imag)
    whole = math.log(x.dtype(real + 1.0, imag))
    return x.dtype(exact if small else whole.real, whole.imag)


def hyperbolic_sine[C: cfp](x: C) -> C:
    """sinh(real) cos(imag) + i cosh(real) sin(imag)."""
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
    """cosh(real) cos(imag) + i sinh(real) sin(imag)."""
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


def cosine[C: cfp](x: C) -> C:
    """cos x is cosh(ix)."""
    return math.cosh(x.dtype(-x.imag, x.real))


def tangent[C: cfp](x: C) -> C:
    """tan x is -i tanh(ix)."""
    turned = math.tanh(x.dtype(-x.imag, x.real))
    return x.dtype(turned.imag, -turned.real)


def hyperbolic_arcsine[C: cfp](x: C) -> C:
    """Kahan's form from the roots s1 of 1 + ix and s2 of 1 - ix."""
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
    """Kahan's form from the roots of x - 1 and x + 1: asinh(Re(conj(s1) s2)) + 2i atan2(Im s1, Re s2)."""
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
    upright = x.dtype(imag, real.dtype(1.5707963267948966))
    lone = upright if real == 0.0 and imag != imag else finite
    return endless if math.isinf(real) or math.isinf(imag) else lone


def hyperbolic_arctangent[C: cfp](x: C) -> C:
    """The inverse hyperbolic tangent from one logarithm and one angle, for a = |real| and b = imag."""
    real, imag = x.real, x.imag
    size = math.abs(real)
    gap = (1.0 - size) * (1.0 - size) + imag * imag
    by_real = math.abs(imag) <= size
    ratio = imag / real if by_real else real / imag
    far = 0.5 / (real * 0.5 + imag * ratio * 0.5) if by_real else ratio * 0.5 / (real * ratio * 0.5 + imag * 0.5)
    beside = 0.25 * (math.log(4.0 * size) - 2.0 * math.log(math.hypot(1.0 - size, imag)))
    near = math.copysign(beside if gap < 7.888609052210118e-31 else 0.25 * math.log1p(4.0 * size / gap), real)
    angle = 0.5 * math.atan2(imag + imag, (1.0 - size) * (1.0 + size) - imag * imag)
    upright = 1.5707963267948966 if imag == imag else imag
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
    """acos x from acosh x, which is i acos x on one side of the real axis and -i acos x on the other."""
    turned = math.acosh(x)
    return x.dtype(math.abs(turned.imag), math.copysign(turned.real, -x.imag))


def arctangent[C: cfp](x: C) -> C:
    """atan x is -i atanh(ix)."""
    turned = math.atanh(x.dtype(-x.imag, x.real))
    return x.dtype(turned.imag, -turned.real)


def power[C: cfp](x: C, y: C) -> C:
    """x**y as e**(y ln x)."""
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
    """sin(pi x): sinpi(real) cosh(pi imag) + i cospi(real) sinh(pi imag)."""
    spread, lost = _product_with(x.imag, 3.140625, 0.0009676535897932385)
    sine, cosine = _of_pi_times(x.real)
    real, imag = _grown(spread, lost, sine, cosine)
    return x.dtype(real, math.copysign(x.imag, x.imag * cosine) if x.imag == 0.0 else imag)


def cosine_of_pi_times[C: cfp](x: C) -> C:
    """cos(pi x), formed as `sine_of_pi_times` forms the sine."""
    spread, lost = _product_with(x.imag, 3.140625, 0.0009676535897932385)
    sine, cosine = _of_pi_times(x.real)
    real, imag = _grown(spread, lost, cosine, sine)
    return x.dtype(real, -math.copysign(x.imag, x.imag * sine) if x.imag == 0.0 else -imag)


def tangent_of_pi_times[C: cfp](x: C) -> C:
    """tan(pi x) from T = tan(pi real) and H = tanh(pi imag)."""
    spread, lost = _product_with(x.imag, 3.140625, 0.0009676535897932385)
    sine, cosine = _of_pi_times(x.real)
    along = sine / cosine
    grown = math.cosh(spread)
    across = math.tanh(spread) + lost / (grown * grown)
    scale = 1.0 + along * along * across * across
    turned = x.dtype(along / grown / grown / scale, across * (1.0 + along * along) / scale)
    upright = x.dtype(math.copysign(0.0, x.real), 1.0 / across)
    return x.dtype(along, x.imag) if x.imag == 0.0 else upright if math.isinf(along) else turned


def cardinal_sine[C: cfp](x: C) -> C:
    """sin(pi x) / (pi x), and 1 at zero."""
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
    """cos x - 1 without the cancellation near zero."""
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
    """a * b + c, each part rounded as the 2 operators round it."""
    return a * b + c


def sine_and_cosine[C: cfp](x: C) -> tuple[C, C]:
    return math.sin(x), math.cos(x)


def sine_and_cosine_of_pi_times[C: cfp](x: C) -> tuple[C, C]:
    return math.sinpi(x), math.cospi(x)
