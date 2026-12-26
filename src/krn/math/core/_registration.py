import itertools
from collections.abc import Callable, Sequence
from functools import partial
from types import FunctionType

from ..._internals.forms import underlying
from ..._internals.operation import add_row, has_row_for, refuse, selects
from ...compiler.dtypes import C64, C128, COMPLEX, F32, F64, HALF, I32, RATIONAL, U1, Dtype
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Select
from ...compiler.source import plain
from ...types.numbers.scalar import Scalar
from ...types.rounding import ra, rd, rn, ru, rz
from .. import (
    bit_rows,
    complex_rows,
    directed,
    float_rows,
    half_directed,
    half_fused,
    half_length,
    half_rows,
    integer_rows,
    rational_rows,
    rounded,
    wide_rows,
)
from ._average import _average
from ._base import INTEGERS, LOWERED, Expr, Op, Span, Target, Tensor, Tile
from ._operand_sets import FLOATS, PACKED, PACKED_FLOAT, UNSIGNED_PACKED, Lanes
from ._saturating import saturated
from .abs import abs
from .abs_diff import abs_diff
from .absolute_difference import absolute_difference
from .absolute_result import absolute_result
from .acos import acos
from .acosh import acosh
from .add import add
from .angle import angle
from .asin import asin
from .asinh import asinh
from .atan import atan
from .atanh import atanh
from .avg import avg
from .ceil import ceil
from .clip import clip
from .copysign import copysign
from .cos import cos
from .cosh import cosh
from .cospi import cospi
from .div import div
from .exp2 import exp2
from .exp10 import exp10
from .expm1 import expm1
from .floor import floor
from .fma import fma
from .fmod import fmod
from .functions import (
    conj,
    cosm1,
    deg2rad,
    erfi,
    erfi_wide,
    fdim,
    float_power,
    fmax,
    fmin,
    frexp,
    heaviside,
    ilogb,
    imag,
    isinf,
    llrint,
    llround,
    log_ndtr,
    logb,
    modf,
    partial_remainder,
    rad2deg,
    remquo,
    signbit,
    sinc,
    sincos,
    sincospi,
    spacing,
    truncated,
    xlog1py,
    xlogy,
)
from .functions import llrint as lrint
from .functions import llround as lround
from .gelu import gelu
from .hypot import hypot
from .isfinite import isfinite
from .isnan import isnan
from .ldexp import ldexp
from .log1p import log1p
from .log2 import log2
from .log10 import log10
from .max import max
from .min import min
from .mul import mul
from .ndtr import ndtr
from .nextafter import nextafter
from .packed_rows import packed_rows
from .pow import pow
from .real import real
from .recip import recip
from .relu import relu
from .remainder import remainder
from .replace_eq import replace_eq
from .replace_ge import replace_ge
from .replace_gt import replace_gt
from .replace_le import replace_le
from .replace_lt import replace_lt
from .replace_nan import replace_nan
from .replace_ne import replace_ne
from .round import round
from .round_away import round_away
from .rsqrt import rsqrt
from .saturating_add import saturating_add
from .saturating_sub import saturating_sub
from .sign import sign
from .sinh import sinh
from .sinpi import sinpi
from .sqrt import sqrt
from .square import square
from .sub import sub
from .tan import tan
from .tanpi import tanpi
from .trunc import trunc
from .unpack import unpack


def _pick(name: str) -> Lanes:
    """The larger or smaller of two packed lanes: a compare and a select on the lane values."""
    op = Op.GT if name == "max" else Op.LT

    def build(args: Sequence[Expr], span: Span) -> Expr:
        a, b = args
        return Select(a.type, BinaryNode(U1, op, a, b, span=span), a, b, span=span)

    return build


refuse(
    replace_nan,
    Target,
    operands=INTEGERS,
    reason="replace_nan takes a float: an integer has no NaN to replace",
    instead="convert the operand to f32 with .to(T.f32), then call replace_nan",
)


def _register_packed() -> None:
    """The packed rows of the general functions, which the table of each function takes by operand type."""
    packed_rows(saturating_add, "saturating_add", partial(saturated, Op.ADD), native=PACKED)
    packed_rows(saturating_sub, "saturating_sub", partial(saturated, Op.SUB), native=PACKED)
    packed_rows(avg, "avg", _average, native=UNSIGNED_PACKED)
    packed_rows(abs_diff, "abs_diff", absolute_difference, native=PACKED, result=absolute_result)
    _register_extremum(max, "max")
    _register_extremum(min, "min")


def _register_extremum(function: Callable[..., Scalar], name: str) -> None:
    """The packed rows of `max` or `min`, whose overloads take tiles as well as scalars."""
    packed_rows(function, name, _pick(name), native=PACKED)


_register_packed()


refuse(
    unpack,
    Target,
    operands=PACKED_FLOAT,
    reason="unpack of a float word is not defined: each lane would convert by value from its bits, which is not the "
    "float it holds",
    instead="load, store or copy the float word, or unpack an integer word such as u16x2",
)


def _register_complex() -> None:
    """Register the complex rows of the functions above."""
    wider = frozenset({C64, C128})
    halves = (add, sub, mul, div, recip, conj, real, imag, replace_nan, isnan, isinf, isfinite, round, square, fma)
    rows: tuple[tuple[Callable[..., Scalar | Tile | Tensor], FunctionType], ...] = (
        (abs, complex_rows.modulus),
        (add, complex_rows.total),
        (sub, complex_rows.difference),
        (mul, complex_rows.product),
        (conj, complex_rows.conjugate),
        (real, complex_rows.real_part),
        (imag, complex_rows.imaginary_part),
        (angle, complex_rows.argument),
        (replace_nan, complex_rows.without_nan),
        (isnan, complex_rows.is_nan),
        (isinf, complex_rows.is_infinite),
        (isfinite, complex_rows.is_finite),
        (round, complex_rows.rounded),
        (square, complex_rows.squared),
        (recip, complex_rows.reciprocal),
        (div, complex_rows.quotient),
        (sign, complex_rows.unit),
        (expm1, complex_rows.exponential_minus_one),
        (exp2, complex_rows.two_to_the),
        (log2, complex_rows.logarithm_base_two),
        (log10, complex_rows.logarithm_base_ten),
        (log1p, complex_rows.logarithm_of_one_plus),
        (sinh, complex_rows.hyperbolic_sine),
        (cosh, complex_rows.hyperbolic_cosine),
        (cos, complex_rows.cosine),
        (tan, complex_rows.tangent),
        (asin, complex_rows.arcsine),
        (acos, complex_rows.arccosine),
        (atan, complex_rows.arctangent),
        (asinh, complex_rows.hyperbolic_arcsine),
        (acosh, complex_rows.hyperbolic_arccosine),
        (atanh, complex_rows.hyperbolic_arctangent),
        (pow, complex_rows.power),
        (float_power, complex_rows.power),
        (exp10, complex_rows.ten_to_the),
        (sinpi, complex_rows.sine_of_pi_times),
        (cospi, complex_rows.cosine_of_pi_times),
        (tanpi, complex_rows.tangent_of_pi_times),
        (sinc, complex_rows.cardinal_sine),
        (deg2rad, complex_rows.in_radians),
        (rad2deg, complex_rows.in_degrees),
        (rsqrt, complex_rows.reciprocal_root),
        (cosm1, complex_rows.cosine_minus_one),
        (xlogy, complex_rows.times_logarithm),
        (xlog1py, complex_rows.times_logarithm_of_one_plus),
        (fma, complex_rows.fused_product),
    )
    for function, body in rows:
        add_row(function, Target, operands=COMPLEX if function in halves else wider)(body)
    add_row(sincos, Target, operands=wider)(complex_rows.sine_and_cosine)
    add_row(sincospi, Target, operands=wider)(complex_rows.sine_and_cosine_of_pi_times)


def _register_rationals() -> None:
    """Register the rows of the functions above that are closed over the fractions."""
    rows = (
        (add, rational_rows.total),
        (sub, rational_rows.difference),
        (mul, rational_rows.product),
        (div, rational_rows.quotient),
        (recip, rational_rows.reciprocal),
        (abs, rational_rows.magnitude),
        (sign, rational_rows.direction),
        (square, rational_rows.squared),
        (floor, rational_rows.below),
        (ceil, rational_rows.above),
        (trunc, rational_rows.toward_zero),
        (round, rational_rows.nearest),
        (fmax, rational_rows.larger),
        (fmin, rational_rows.smaller),
    )
    for function, body in rows:
        add_row(function, Target, operands=RATIONAL)(plain(body))


def _register_integers() -> None:
    """Register the integer rows of the functions above that are closed over the integers."""
    rows = (
        (floor, integer_rows.whole),
        (ceil, integer_rows.whole),
        (trunc, integer_rows.whole),
        (fmax, integer_rows.larger),
        (fmin, integer_rows.smaller),
        (relu, integer_rows.rectified),
        (heaviside, integer_rows.step),
        (isnan, integer_rows.never),
        (isinf, integer_rows.never),
        (isfinite, integer_rows.always),
        (signbit, integer_rows.negative),
        (fmod, integer_rows.truncated_remainder),
        (fdim, integer_rows.positive_difference),
        (copysign, integer_rows.signed_as),
        (fma, integer_rows.product_plus),
    )
    for function, body in rows:
        add_row(function, Target, operands=INTEGERS)(body)
    add_row(ilogb, Target, operands=INTEGERS)(integer_rows.whole_exponent)


def _register_half() -> None:
    """Register the rows of the functions above that walk the grid of a half precision operand's own type."""
    add_row(ldexp, Target, operands=HALF | {I32})(plain(bit_rows.scaled))
    for family in LOWERED:
        add_row(nextafter, family, operands=HALF)(half_rows.following)


def _register_exact_halves() -> None:
    """Give the functions whose own bodies are exact in a half type those bodies as their half form."""
    exact = (
        add,
        sub,
        mul,
        div,
        recip,
        square,
        fdim,
        clip,
        fmax,
        fmin,
        heaviside,
        relu,
        sign,
        isnan,
        isinf,
        isfinite,
        replace_eq,
        replace_ne,
        replace_lt,
        replace_le,
        replace_gt,
        replace_ge,
        replace_nan,
        remainder,
        remquo,
        llrint,
        llround,
        lrint,
        lround,
        spacing,
        real,
        imag,
        ilogb,
        logb,
        partial_remainder,
    )
    for function, family in itertools.product(exact, LOWERED):
        own = underlying(function)
        if own is not None and (missing := _halves_without(own, family)):
            add_row(own, family, operands=missing)(own)
    _register_bit_halves()


def _halves_without(own: FunctionType, family: type[Target]) -> frozenset[Dtype]:
    """The half types that have no form of the function `own` on `family`: the operands of the family's refusal,
    which a row registered for exactly them takes the place of."""
    return frozenset(dtype for dtype in HALF if not has_row_for(own, dtype, family))


def _register_bit_halves() -> None:
    """Give the basic functions a form on the bits of a half precision value, on each target family whose own row
    refuses the type: the sign functions, the whole-number roundings and the split into a mantissa and an exponent
    (`bit_rows`), and the remainder of a division toward zero, which is exact by its steps (`remainder`)."""
    rows = (
        (copysign, bit_rows.signed_as),
        (trunc, bit_rows.toward_zero),
        (floor, bit_rows.downward),
        (ceil, bit_rows.upward),
    )
    for (function, body), family in itertools.product(rows, LOWERED):
        own = underlying(function)
        if own is not None and (missing := _halves_without(own, family)):
            add_row(own, family, operands=missing)(plain(body))
    for family in LOWERED:
        others = ((signbit, bit_rows.negative_bit), (modf, bit_rows.split), (frexp, bit_rows.parted))
        for function, other in others:
            own = underlying(function)
            if own is not None and (missing := _halves_without(own, family)):
                add_row(own, family, operands=missing)(plain(other))
        if (own := underlying(fmod)) is not None and (missing := _halves_without(own, family)):
            add_row(own, family, operands=missing)(truncated)


def _register_directed_halves() -> None:
    """Give the modes of the sum, the difference, the product and the quotient a form in a half type, on each target
    family with no directed instruction for it: the result rounded to nearest, stepped by the sign of its exact residual
    (`half_directed`)."""
    rows = (
        (rounded.add_rd, half_directed.sum_down),
        (rounded.mul_rd, half_directed.product_down),
        (rounded.div_rd, half_directed.quotient_down),
        (fma, half_fused.fused),
        (rounded.fma_rd, half_fused.fused_down),
        (hypot, half_length.length),
        *((composed, None) for composed in (rounded.add_ru, rounded.add_rz, rounded.mul_ru, rounded.mul_rz)),
        *((composed, None) for composed in (rounded.div_ru, rounded.div_rz, rounded.fma_ru, rounded.fma_rz)),
        *((composed, None) for composed in (rounded.sub_rd, rounded.sub_ru, rounded.sub_rz)),
    )
    for (function, body), family in itertools.product(rows, LOWERED):
        own = underlying(function)
        if own is not None and (missing := _halves_without(own, family)):
            add_row(own, family, operands=missing)(own if body is None else plain(body))


def _register_wide() -> None:
    """Register the float64 rows of the functions above that have one, on every target with a 64-bit float."""
    rows = (
        (erfi, erfi_wide),
        (rounded.fma_rd, plain(directed.wide_fused_down)),
        (ndtr, wide_rows.ndtr),
        (log_ndtr, wide_rows.log_ndtr),
        (gelu, wide_rows.gelu),
    )
    for function, body in rows:
        add_row(function, Target, operands=frozenset({F64}))(body)


def _register_floats() -> None:
    """Register specializations for floating-point operands."""
    add_row(ilogb, Target, operands=frozenset({F32}))(plain(bit_rows.binary_exponent))
    rows = (
        (avg, float_rows.mean),
        (saturating_add, float_rows.held_sum),
        (saturating_sub, float_rows.held_difference),
    )
    for function, body in rows:
        add_row(function, Target, operands=FLOATS)(body)


_register_complex()


_register_rationals()


_register_integers()


_register_half()


_register_exact_halves()


_register_directed_halves()


_register_wide()


_register_floats()


def _register_modes() -> None:
    """Name the operation each rounding mode of a function selects; the mode a call leaves out is the function."""
    selects("rounding", {rd: rounded.add_rd, ru: rounded.add_ru, rz: rounded.add_rz}, default=rn)(add)
    selects("rounding", {rd: rounded.sub_rd, ru: rounded.sub_ru, rz: rounded.sub_rz}, default=rn)(sub)
    selects("rounding", {rd: rounded.mul_rd, ru: rounded.mul_ru, rz: rounded.mul_rz}, default=rn)(mul)
    selects("rounding", {rd: rounded.div_rd, ru: rounded.div_ru, rz: rounded.div_rz}, default=rn)(div)
    selects("rounding", {rd: rounded.fma_rd, ru: rounded.fma_ru, rz: rounded.fma_rz}, default=rn)(fma)
    selects("rounding", {rd: rounded.recip_rd, ru: rounded.recip_ru, rz: rounded.recip_rz}, default=rn)(recip)
    selects("rounding", {rd: rounded.sqrt_rd, ru: rounded.sqrt_ru, rz: rounded.sqrt_rz}, default=rn)(sqrt)
    selects("rounding", {rd: floor, ru: ceil, rz: trunc, ra: round_away}, default=rn)(round)


_register_modes()
