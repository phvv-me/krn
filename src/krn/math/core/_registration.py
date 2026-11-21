"""The rows that are registered on the functions of `krn.math` after all of them exist."""

import itertools
from collections.abc import Callable, Sequence
from types import FunctionType

from ..._internals.forms import underlying
from ..._internals.operation import Container, has_row_for, refuse, selects, specialize
from ...compiler.dtypes import C64, C128, COMPLEX, F32, F64, HALF, I32, INTEGERS, RATIONAL, U1, Dtype
from ...compiler.ir import Binary as BinaryNode
from ...compiler.ir import Expr, Op, Select
from ...compiler.source import plain
from ...errors import Span
from ...facts.targets import CPU, NV, Apple, Target
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...types.numbers.scalar import Scalar
from ...types.rounding import ra, rd, rn, ru, rz
from .. import (
    apple_rows,
    bit_rows,
    complex_rows,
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
from ._operand_sets import FLOATS, PACKED, PACKED_FLOAT, UNSIGNED_PACKED, Lanes
from ._saturating_add import _saturating_add
from ._saturating_sub import _saturating_sub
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
from .conj import conj
from .copysign import copysign
from .cos import cos
from .cosh import cosh
from .cosm1 import cosm1
from .cospi import cospi
from .deg2rad import deg2rad
from .div import div
from .erfi import erfi
from .erfi_wide import erfi_wide
from .exp2 import exp2
from .exp10 import exp10
from .expm1 import expm1
from .fdim import fdim
from .float_power import float_power
from .floor import floor
from .fma import fma
from .fmax import fmax
from .fmin import fmin
from .fmod import fmod
from .frexp import frexp
from .gelu import gelu
from .heaviside import heaviside
from .hypot import hypot
from .ilogb import ilogb
from .imag import imag
from .isfinite import isfinite
from .isinf import isinf
from .isnan import isnan
from .ldexp import ldexp
from .llrint import llrint
from .llrint import llrint as lrint
from .llround import llround
from .llround import llround as lround
from .log1p import log1p
from .log2 import log2
from .log10 import log10
from .log_ndtr import log_ndtr
from .logb import logb
from .max import max
from .min import min
from .modf import modf
from .mul import mul
from .ndtr import ndtr
from .nextafter import nextafter
from .packed_rows import packed_rows
from .partial_remainder import partial_remainder
from .pow import pow
from .rad2deg import rad2deg
from .real import real
from .recip import recip
from .relu import relu
from .remainder import remainder
from .remquo import remquo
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
from .signbit import signbit
from .sinc import sinc
from .sincos import sincos
from .sincospi import sincospi
from .sinh import sinh
from .sinpi import sinpi
from .spacing import spacing
from .sqrt import sqrt
from .square import square
from .sub import sub
from .tan import tan
from .tanpi import tanpi
from .trunc import trunc
from .truncated import truncated
from .unpack import unpack
from .xlog1py import xlog1py
from .xlogy import xlogy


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
    packed_rows(saturating_add, "saturating_add", _saturating_add, native=PACKED)
    packed_rows(saturating_sub, "saturating_sub", _saturating_sub, native=PACKED)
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
    """Register the complex rows of the functions above.

    Each body of `complex_rows` is the row its function takes for a `c64` or a `c128` operand, on every target that
    has the float type of the parts. The bodies that only move, compare or do the arithmetic of parts are the rows
    of a `c32` too, in half parts, as its operators are; every other function computes in `c64` and rounds once, as
    the bodies scale by powers of two that a half does not hold."""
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
        specialize(function, Target, operands=COMPLEX if function in halves else wider)(body)
    specialize(sincos, Target, operands=wider)(complex_rows.sine_and_cosine)
    specialize(sincospi, Target, operands=wider)(complex_rows.sine_and_cosine_of_pi_times)


def _register_rationals() -> None:
    """Register the rows of the functions above that are closed over the fractions.

    Each body of `rational_rows` is the row its function takes on every target, for every rational type; the
    operators of a fraction are the first 4 of them."""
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
        specialize(function, Target, operands=RATIONAL)(plain(body))


def _register_integers() -> None:
    """Register the integer rows of the functions above that are closed over the integers.

    Each body of `integer_rows` is the row its function takes on every target, for every integer type, or for the
    unsigned ones where the signed ones keep the general body."""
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
        specialize(function, Target, operands=INTEGERS)(body)
    specialize(ilogb, Target, operands=INTEGERS)(integer_rows.whole_exponent)  # the place of the highest bit


def _register_half() -> None:
    """Register the rows of the functions above that walk the grid of a half precision operand's own type.

    `nextafter` steps on the bits of the value (`half_rows`) and `ldexp` scales on them (`bit_rows`), on every target.
    The libm family refuses a half precision operand on each of its targets, so the row of `nextafter` names each of
    them. A directed rounding and a fused product of halves have the form their target has and no other: krn computes
    none of them in float32 for its caller."""
    specialize(ldexp, Target, operands=HALF | {I32})(plain(bit_rows.scaled))
    for family in (NV, Apple, CPU):
        specialize(nextafter, family, operands=HALF)(half_rows.following)


def _register_exact_halves() -> None:
    """Give the functions whose own bodies are exact in a half type those bodies as their half form.

    A half precision operand lowers only where a row names its type (`krn._internals.half`). These bodies are the
    arithmetic of the type itself, one correctly rounded operation, or comparisons, selections and the bits of the
    value, so they lose nothing in `f16` or `bf16`: each was exact over the table's sample on the 4 devices. A function
    that is not listed here and has no device half function refuses a half operand by name."""
    exact = (
        add, sub, mul, div, recip, square, fdim, clip, fmax, fmin, heaviside, relu, sign, isnan, isinf, isfinite,
        replace_eq, replace_ne, replace_lt, replace_le, replace_gt, replace_ge, replace_nan, remainder, remquo,
        llrint, llround, lrint, lround, spacing, real, imag, ilogb, logb, partial_remainder,
    )  # fmt: skip
    for function, family in itertools.product(exact, (NV, Apple, CPU)):
        own = underlying(function)
        if own is not None and (missing := _halves_without(own, family)):
            specialize(own, family, operands=missing)(own)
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
    for (function, body), family in itertools.product(rows, (NV, Apple, CPU)):
        own = underlying(function)
        if own is not None and (missing := _halves_without(own, family)):
            specialize(own, family, operands=missing)(plain(body))
    for family in (NV, Apple, CPU):  # the rows of another shape: a flag, and a pair
        others = ((signbit, bit_rows.negative_bit), (modf, bit_rows.split), (frexp, bit_rows.parted))
        for function, other in others:
            own = underlying(function)
            if own is not None and (missing := _halves_without(own, family)):
                specialize(own, family, operands=missing)(plain(other))
        if (own := underlying(fmod)) is not None and (missing := _halves_without(own, family)):
            specialize(own, family, operands=missing)(truncated)


def _register_directed_halves() -> None:
    """Give the modes of the sum, the difference, the product and the quotient a form in a half type, on each target
    family with no directed instruction for it: the result rounded to nearest, stepped by the sign of its exact
    residual (`half_directed`). A difference is the directed sum of a and the negation of b, its own body. The fused
    product and its modes are one rounding of the exact value on the integers of the bits (`half_fused`), where a
    target has no fused instruction for the type, and `hypot` is one rounding of the exact root (`half_length`)."""
    rows = (
        (rounded.add_rd, half_directed.sum_down), (rounded.add_ru, half_directed.sum_up),
        (rounded.add_rz, half_directed.sum_inward), (rounded.mul_rd, half_directed.product_down),
        (rounded.mul_ru, half_directed.product_up), (rounded.mul_rz, half_directed.product_inward),
        (rounded.div_rd, half_directed.quotient_down), (rounded.div_ru, half_directed.quotient_up),
        (rounded.div_rz, half_directed.quotient_inward), (rounded.sub_rd, None), (rounded.sub_ru, None),
        (rounded.sub_rz, None), (fma, half_fused.fused), (rounded.fma_rd, half_fused.fused_down),
        (rounded.fma_ru, half_fused.fused_up), (rounded.fma_rz, half_fused.fused_inward),
        (hypot, half_length.length),
    )  # fmt: skip
    for (function, body), family in itertools.product(rows, (NV, Apple, CPU)):
        own = underlying(function)
        if own is not None and (missing := _halves_without(own, family)):
            specialize(own, family, operands=missing)(own if body is None else plain(body))


def _register_wide() -> None:
    """Register the float64 rows of the functions above that have one, on every target with a 64-bit float."""
    rows = (
        (erfi, erfi_wide),
        (rounded.add_rd, wide_rows.sum_down),
        (rounded.add_ru, wide_rows.sum_up),
        (rounded.add_rz, wide_rows.sum_inward),
        (rounded.mul_rd, wide_rows.product_down),
        (rounded.mul_ru, wide_rows.product_up),
        (rounded.mul_rz, wide_rows.product_inward),
        (rounded.div_rd, wide_rows.quotient_down),
        (rounded.div_ru, wide_rows.quotient_up),
        (rounded.div_rz, wide_rows.quotient_inward),
        (rounded.recip_rd, wide_rows.reciprocal_down),
        (rounded.recip_ru, wide_rows.reciprocal_up),
        (rounded.recip_rz, wide_rows.reciprocal_inward),
        (rounded.sqrt_rd, wide_rows.root_down),
        (rounded.sqrt_ru, wide_rows.root_up),
        (rounded.sqrt_rz, wide_rows.root_down),
        (rounded.fma_rd, wide_rows.fused_down),
        (rounded.fma_ru, wide_rows.fused_up),
        (rounded.fma_rz, wide_rows.fused_inward),
        (ndtr, wide_rows.ndtr),
        (log_ndtr, wide_rows.log_ndtr),
        (gelu, wide_rows.gelu),
    )
    for function, body in rows:
        specialize(function, Target, operands=frozenset({F64}))(body)


def _register_apple() -> None:
    """Register the rows of libm functions that the Apple GPU lacks or has less exact, by the container they take."""
    single = frozenset({Container.SCALAR, Container.TENSOR})
    specialize(log1p, Apple, operands=frozenset({F32}), kinds=frozenset({Container.TILE}))(apple_rows.log1p_kahan)
    specialize(log1p, Apple, operands=frozenset({F32}), kinds=single)(apple_rows.log1p_fdlibm)


def _register_floats() -> None:
    """Register the float rows of functions written for the integers that have a meaning for a float too."""
    rows = (
        (avg, float_rows.mean),
        (saturating_add, float_rows.held_sum),
        (saturating_sub, float_rows.held_difference),
    )
    for function, body in rows:
        specialize(function, Target, operands=FLOATS)(body)


_register_complex()


_register_rationals()


_register_apple()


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
