"""Typed kernel math: a float function returns the IEEE result for an invalid or pole argument (NaN or infinity), and
integer division by zero raises ZeroDivisionError. Integer overflow raises only in the `checked_*` forms, since plain
integer operators wrap. The selecting and sign operations, float-to-float conversion, the comparisons and
the NaN predicates pass a NaN through instead."""

import builtins
import itertools
import math as _math
from collections.abc import Callable, Sequence
from functools import reduce
from types import FunctionType
from typing import overload

from krn._internals.forms import (
    Analytic,
    Binary,
    Classified,
    Fused,
    Modulus,
    Power,
    Predicate,
    Rounded,
    RoundedQuotient,
    Unary,
    Wholed,
    underlying,
)
from krn._internals.operation import (
    FLOAT32_64,
    Builder,
    Container,
    FloatFamily,
    Services,
    at_least,
    compose,
    compose_aligned,
    declaration,
    has_row_for,
    missing,
    native,
    operation,
    refuse,
    same_as,
    selects,
    selects_by,
    specialize,
)
from krn.compiler.contract import Reproducibility
from krn.compiler.dtypes import (
    BF16,
    BF16X2,
    C64,
    C128,
    COMPLEX,
    F16,
    F16X2,
    F32,
    F64,
    HALF,
    I8X4,
    I16X2,
    I32,
    I64,
    INTEGERS,
    PY_FLOAT,
    PY_INT,
    RATIONAL,
    U1,
    U8,
    U8X4,
    U16,
    U16X2,
    U32,
    U64,
    Dtype,
    Kind,
    packed,
    sint,
    uint,
)
from krn.compiler.ir import (
    Binary as BinaryNode,
)
from krn.compiler.ir import (
    Cast,
    Const,
    Expr,
    Fn,
    Intrinsic,
    Math,
    Op,
    Select,
    TileType,
    Truncate,
    ValueType,
)
from krn.compiler.ir import (
    Unary as UnaryNode,
)
from krn.compiler.source import plain
from krn.errors import CaptureError, ConstantOverflowError, Span
from krn.facts.targets import AMD, CPU, NV, Apple, Feature, Intel, Target
from krn.frontend.declarations import intercepted_by_capture, native_only
from krn.frontend.iteration import sum
from krn.frontend.kernel import kernel
from krn.frontend.memory import Vector
from krn.frontend.scopes import brev, clz, ffs, popc
from krn.frontend.scopes import libm as _libm
from krn.frontend.tensor import Tensor
from krn.frontend.tile import Rank, Tile
from krn.math import (
    apple_rows,
    bit_rows,
    classified,
    complex_rows,
    float_rows,
    half_composed,
    half_directed,
    half_fused,
    half_length,
    half_rows,
    integer_rows,
    rational_rows,
    rounded,
    wide_rows,
)
from krn.math.airy import airy, airy_ai, airye
from krn.math.bessel import i0, i0e, i1, i1e, iv, j0, j1, jn, k0, k1, kn, kv, y0, y1, yn
from krn.math.bessel_jy import jv, yv
from krn.math.bits import (
    bitcast,
    double_as_longlong,
    float_as_int,
    float_as_uint,
    int_as_float,
    longlong_as_double,
    uint_as_float,
)
from krn.math.combinatorics import comb, factorial, factorial2, factorialk, perm, stirling2
from krn.math.composed import sqrt_composed
from krn.math.cuda_names import fdim, norm3d, norm4d, rcbrt, rhypot, rnorm3d, rnorm4d, sincospi
from krn.math.distributions import (
    bdtr,
    bdtrc,
    chdtr,
    chdtrc,
    fdtr,
    fdtrc,
    gdtr,
    gdtrc,
    nbdtr,
    nbdtrc,
    pdtr,
    pdtrc,
    stdtr,
)
from krn.math.elementwise import (
    angle,
    conj,
    conjugate,
    deg2rad,
    degrees,
    float_power,
    fmax,
    fmin,
    frexp,
    gcd,
    heaviside,
    imag,
    isinf,
    lcm,
    logaddexp,
    logaddexp2,
    modf,
    rad2deg,
    radians,
    real,
    sign,
    signbit,
    sincos,
    spacing,
    square,
)
from krn.math.ellipsoidal import ellip_harm, ellip_harm_2, ellip_normal
from krn.math.elliptic import (
    ellipe,
    ellipeinc,
    ellipj,
    ellipk,
    ellipkinc,
    ellipkm1,
    elliprc,
    elliprd,
    elliprf,
    elliprg,
    elliprj,
)
from krn.math.erf_family import dawsn, erfcinv, erfcx, erfi, erfi_wide, erfinv
from krn.math.exponent_rounding import ilogb, llrint, llround, logb
from krn.math.exponential_integrals import exp1, expi, expn, shichi, sici, spence
from krn.math.fresnel import fresnel
from krn.math.gamma_beta import (
    agm,
    beta,
    betainc,
    betaincc,
    betainccinv,
    betaincinv,
    betaln,
    binom,
    digamma,
    gammainc,
    gammaincc,
    gammainccinv,
    gammaincinv,
    gammaln,
    gammasgn,
    multigammaln,
    poch,
    polygamma,
    powm1,
    rgamma,
    zeta,
    zetac,
)
from krn.math.gamma_function import gamma
from krn.math.hypergeometric import hyp0f1, hyp1f1, hyp2f1, hyperu
from krn.math.information import (
    boxcox,
    boxcox1p,
    entr,
    exprel,
    huber,
    inv_boxcox,
    inv_boxcox1p,
    kl_div,
    pseudo_huber,
    rel_entr,
    xlog1py,
    xlogy,
)
from krn.math.integer_ops import (
    bitwise_count,
    bswap16,
    bswap32,
    bswap64,
    fns,
    hadd,
    mul24,
    mul64hi,
    mulhi,
    sad,
    uhadd,
    umul24,
    umul64hi,
    umulhi,
    usad,
    vsads,
    vsadu,
)
from krn.math.lambert import lambertw, lambertw_minus_one, wrightomega
from krn.math.legendre_degree import lpmv
from krn.math.legendre_q import lqmn, lqn
from krn.math.mathieu import mathieu_a, mathieu_b, mathieu_cem, mathieu_sem
from krn.math.normal import _erfc_corrected, expit, log_expit, log_ndtr, logit, ndtr, ndtri, ndtri_exp, owens_t
from krn.math.parabolic_cylinder import pbdv, pbvv
from krn.math.parabolic_w import pbwa
from krn.math.polynomials import (
    assoc_laguerre,
    assoc_legendre_p,
    chebyc,
    chebys,
    chebyshev_polynomial_t,
    chebyshev_polynomial_u,
    chebyshev_polynomial_v,
    chebyshev_polynomial_w,
    chebyt,
    chebyu,
    gegenbauer,
    genlaguerre,
    hermite,
    hermite_polynomial_h,
    hermite_polynomial_he,
    hermitenorm,
    jacobi,
    laguerre,
    laguerre_polynomial_l,
    legendre,
    legendre_polynomial_p,
    sh_chebyt,
    sh_chebyu,
    sh_jacobi,
    sh_legendre,
    shifted_chebyshev_polynomial_t,
    shifted_chebyshev_polynomial_u,
    shifted_chebyshev_polynomial_v,
    shifted_chebyshev_polynomial_w,
    sph_legendre_p,
)
from krn.math.remainder import partial_remainder, remainder, remquo, truncated
from krn.math.roots import (
    roots_chebyc,
    roots_chebys,
    roots_chebyt,
    roots_chebyu,
    roots_gegenbauer,
    roots_genlaguerre,
    roots_hermite,
    roots_hermitenorm,
    roots_jacobi,
    roots_laguerre,
    roots_legendre,
    roots_sh_chebyt,
    roots_sh_chebyu,
    roots_sh_jacobi,
    roots_sh_legendre,
)
from krn.math.series import chebval, polyval
from krn.math.spheroidal import obl_ang1, obl_ang1_cv, obl_cv, pro_ang1, pro_ang1_cv, pro_cv
from krn.math.trig_degrees import cosdg, cosm1, cotdg, diric, radian, sinc, sindg, tandg
from krn.math.voigt import voigt_profile
from krn.math.zeros import (
    ai_zeros,
    bi_zeros,
    jn_zeros,
    jnjnp_zeros,
    jnp_zeros,
    jnyn_zeros,
    y0_zeros,
    y1_zeros,
    y1p_zeros,
    yn_zeros,
    ynp_zeros,
)
from krn.types import ℝ, cfp, f32, i32, u32
from krn.types.classes import Class
from krn.types.numbers.floating import fp
from krn.types.numbers.integer import Integer, Packed, i8, i8x4, i16, i16x2, i64, u1, u8, u8x4, u16, u16x2, u64
from krn.types.numbers.scalar import Ordered, Scalar
from krn.types.rounding import ra, rd, rn, ru, rz

Γ = gamma  # the standard symbol of the gamma function: the same operation, so Γ(n + 1) is n!
pi: float = _math.pi
e: float = _math.e
tau: float = _math.tau
inf: float = _math.inf
nan: float = _math.nan

__all__ = [
    "Γ",
    "abs",
    "abs_diff",
    "absolute",
    "acos",
    "acosh",
    "add",
    "agm",
    "ai_zeros",
    "airy",
    "airy_ai",
    "airye",
    "angle",
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctan2",
    "arctanh",
    "asin",
    "asinh",
    "assoc_laguerre",
    "assoc_legendre_p",
    "atan",
    "atan2",
    "atanh",
    "avg",
    "bdtr",
    "bdtrc",
    "beta",
    "betainc",
    "betaincc",
    "betainccinv",
    "betaincinv",
    "betaln",
    "bfe",
    "bfi",
    "bi_zeros",
    "binom",
    "bitcast",
    "bitwise_count",
    "boxcox",
    "boxcox1p",
    "brev",
    "bswap16",
    "bswap32",
    "bswap64",
    "byte_perm",
    "cbrt",
    "cdiv",
    "ceil",
    "chdtr",
    "chdtrc",
    "chebval",
    "chebyc",
    "chebys",
    "chebyshev_polynomial_t",
    "chebyshev_polynomial_u",
    "chebyshev_polynomial_v",
    "chebyshev_polynomial_w",
    "chebyt",
    "chebyu",
    "checked_abs",
    "checked_add",
    "checked_cast",
    "checked_mul",
    "checked_neg",
    "checked_shl",
    "checked_sub",
    "clip",
    "clz",
    "comb",
    "conj",
    "conjugate",
    "copysign",
    "cos",
    "cosdg",
    "cosh",
    "cosm1",
    "cospi",
    "cotdg",
    "dawsn",
    "deg2rad",
    "degrees",
    "deinterleave_bits",
    "digamma",
    "diric",
    "div",
    "double_as_longlong",
    "dp2a_hi",
    "dp2a_lo",
    "dp4a",
    "e",
    "ellip_harm",
    "ellip_harm_2",
    "ellip_normal",
    "ellipe",
    "ellipeinc",
    "ellipj",
    "ellipk",
    "ellipkinc",
    "ellipkm1",
    "elliprc",
    "elliprd",
    "elliprf",
    "elliprg",
    "elliprj",
    "entr",
    "erf",
    "erfc",
    "erfcinv",
    "erfcx",
    "erfi",
    "erfinv",
    "eval_chebyc",
    "eval_chebys",
    "eval_chebyt",
    "eval_chebyu",
    "eval_gegenbauer",
    "eval_genlaguerre",
    "eval_hermite",
    "eval_hermitenorm",
    "eval_jacobi",
    "eval_laguerre",
    "eval_legendre",
    "eval_sh_chebyt",
    "eval_sh_chebyu",
    "eval_sh_jacobi",
    "eval_sh_legendre",
    "exp",
    "exp1",
    "exp2",
    "exp10",
    "expi",
    "expit",
    "expm1",
    "expn",
    "exprel",
    "fabs",
    "factorial",
    "factorial2",
    "factorialk",
    "fdim",
    "fdtr",
    "fdtrc",
    "ffs",
    "float_as_int",
    "float_as_uint",
    "float_power",
    "floor",
    "fma",
    "fmax",
    "fmin",
    "fmod",
    "fns",
    "fresnel",
    "frexp",
    "funnelshift_l",
    "funnelshift_lc",
    "funnelshift_r",
    "funnelshift_rc",
    "gamma",
    "gammainc",
    "gammaincc",
    "gammainccinv",
    "gammaincinv",
    "gammaln",
    "gammasgn",
    "gcd",
    "gdtr",
    "gdtrc",
    "gegenbauer",
    "gelu",
    "genlaguerre",
    "hadd",
    "heaviside",
    "hermite",
    "hermite_polynomial_h",
    "hermite_polynomial_he",
    "hermitenorm",
    "huber",
    "hyp0f1",
    "hyp1f1",
    "hyp2f1",
    "hyperu",
    "hypot",
    "i0",
    "i0e",
    "i1",
    "i1e",
    "ilogb",
    "imag",
    "inf",
    "int_as_float",
    "interleave_bits",
    "inv_boxcox",
    "inv_boxcox1p",
    "is_",
    "isfinite",
    "isinf",
    "isnan",
    "iv",
    "j0",
    "j1",
    "jacobi",
    "jn",
    "jn_zeros",
    "jnjnp_zeros",
    "jnp_zeros",
    "jnyn_zeros",
    "jv",
    "k0",
    "k1",
    "kl_div",
    "kn",
    "kv",
    "laguerre",
    "laguerre_polynomial_l",
    "lambertw",
    "lambertw_minus_one",
    "lcm",
    "ldexp",
    "legendre",
    "legendre_p",
    "legendre_polynomial_p",
    "llrint",
    "llround",
    "log",
    "log1p",
    "log2",
    "log10",
    "log_expit",
    "log_ndtr",
    "logaddexp",
    "logaddexp2",
    "logb",
    "loggamma",
    "logit",
    "longlong_as_double",
    "lop3",
    "lpmv",
    "lqmn",
    "lqn",
    "lrint",
    "lround",
    "mathieu_a",
    "mathieu_b",
    "mathieu_cem",
    "mathieu_sem",
    "max",
    "min",
    "modf",
    "morton2",
    "mul",
    "mul24",
    "mul64hi",
    "mulhi",
    "multigammaln",
    "nan",
    "nbdtr",
    "nbdtrc",
    "ndtr",
    "ndtri",
    "ndtri_exp",
    "nearbyint",
    "nextafter",
    "norm3d",
    "norm4d",
    "obl_ang1",
    "obl_ang1_cv",
    "obl_cv",
    "owens_t",
    "pack",
    "pbdv",
    "pbvv",
    "pbwa",
    "pdtr",
    "pdtrc",
    "perm",
    "pi",
    "poch",
    "polygamma",
    "polyval",
    "popc",
    "pow",
    "powm1",
    "pro_ang1",
    "pro_ang1_cv",
    "pro_cv",
    "pseudo_huber",
    "psi",
    "rad2deg",
    "radian",
    "radians",
    "rcbrt",
    "real",
    "recip",
    "rel_entr",
    "relu",
    "remainder",
    "remquo",
    "replace_eq",
    "replace_ge",
    "replace_gt",
    "replace_le",
    "replace_lt",
    "replace_nan",
    "replace_ne",
    "rgamma",
    "rhypot",
    "rint",
    "rnorm3d",
    "rnorm4d",
    "roots_chebyc",
    "roots_chebys",
    "roots_chebyt",
    "roots_chebyu",
    "roots_gegenbauer",
    "roots_genlaguerre",
    "roots_hermite",
    "roots_hermitenorm",
    "roots_jacobi",
    "roots_laguerre",
    "roots_legendre",
    "roots_sh_chebyt",
    "roots_sh_chebyu",
    "roots_sh_jacobi",
    "roots_sh_legendre",
    "round",
    "rsqrt",
    "sad",
    "saturating_add",
    "saturating_sub",
    "scalbln",
    "scalbn",
    "sh_chebyt",
    "sh_chebyu",
    "sh_jacobi",
    "sh_legendre",
    "shichi",
    "shifted_chebyshev_polynomial_t",
    "shifted_chebyshev_polynomial_u",
    "shifted_chebyshev_polynomial_v",
    "shifted_chebyshev_polynomial_w",
    "sici",
    "sigmoid",
    "sign",
    "signbit",
    "silu",
    "sin",
    "sinc",
    "sincos",
    "sincospi",
    "sindg",
    "sinh",
    "sinpi",
    "softplus",
    "spacing",
    "spence",
    "sph_legendre_p",
    "sqrt",
    "square",
    "stdtr",
    "stirling2",
    "sub",
    "sum",
    "tan",
    "tandg",
    "tanh",
    "tanpi",
    "tau",
    "trunc",
    "uhadd",
    "uint_as_float",
    "umul24",
    "umul64hi",
    "umulhi",
    "unpack",
    "usad",
    "voigt_profile",
    "vsads",
    "vsadu",
    "where",
    "wrightomega",
    "xlog1py",
    "xlogy",
    "y0",
    "y0_zeros",
    "y1",
    "y1_zeros",
    "y1p_zeros",
    "yn",
    "yn_zeros",
    "ynp_zeros",
    "yv",
    "zeta",
    "zetac",
]

type Shape = tuple[int, ...] | None
type Lanes = Callable[[Sequence[Expr], Span], Expr]
PACKED = frozenset({I8X4, U8X4, I16X2, U16X2})
UNSIGNED_PACKED = frozenset({U8X4, U16X2})
EIGHT_BIT = frozenset({sint(8), uint(8)})
SIXTEEN_BIT = frozenset({sint(16), uint(16)})
FLOATS = frozenset({F16, BF16, F32, F64})
NUMBERS = INTEGERS | FLOAT32_64 | {PY_INT, PY_FLOAT}
PACKED_LANES = frozenset({Feature.PACKED_LANES})
ABSOLUTE_RESULT = {I8X4: U8X4, I16X2: U16X2}  # the unsigned word that holds the absolute difference of a signed word
PACKED_FLOAT = frozenset({F16X2, BF16X2})
UNSIGNED = frozenset({U1, U8, U16, U32, U64})
SIGNED = frozenset(INTEGERS - UNSIGNED)


def _instead(name: str) -> str:
    return f"{name} takes two integers of one type, or two packed words of one type: convert both operands to one type"


def _scalars_only(name: str, shape: Shape, span: Span) -> None:
    if shape is not None:
        raise CaptureError(span, f"`{name}` takes scalars: index the tile element and call per element")


def _hold(lower: Services, operands: Sequence[Expr]) -> tuple[Expr, ...]:
    """Each operand held in a variable and read through it, under the names the general functions have always given."""
    names = ("_lhs", "_rhs") if len(operands) == 2 else ("_operand",)
    return tuple(lower.hold(value, name) for value, name in zip(operands, names, strict=True))


def _general(name: str, build: Lanes, guard: Callable[[Services, Sequence[Expr], Span], None] | None = None) -> Builder:
    """A general function on scalars. Its operands are held, a tile is refused by name, and two operands must share one
    type. `guard` runs its failure checks on the held operands before the value is built."""

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        _scalars_only(name, shape, span)
        if len(operands) == 2 and operands[0].dtype != operands[1].dtype:
            got = f"{operands[0].dtype} and {operands[1].dtype}"
            raise CaptureError(span, f"`{name}` needs operands of one type, got {got}")
        held = _hold(lower, operands)
        if guard is not None:
            guard(lower, held, span)
        return build(held, span)

    return lowered


def _lanes(dtype: Dtype, shape: Shape) -> ValueType:
    return TileType(dtype, shape) if shape is not None else dtype


def _saturating_add(args: Sequence[Expr], span: Span) -> Expr:
    """`a + b` clamped to the type's range. The test compares b with the room left in a, so the sum is only computed
    when it fits: no operation overflows, which matters because signed overflow is undefined behavior on the GPUs."""
    a, b = args
    dtype = a.dtype
    if dtype.kind is Kind.UINT:
        top = Const(dtype, (1 << dtype.bits) - 1, span=span)
        room = BinaryNode(dtype, Op.SUB, top, b, span=span)
        grow = BinaryNode(dtype, Op.ADD, a, b, span=span)
        return Select(dtype, BinaryNode(U1, Op.GT, a, room, span=span), top, grow, span=span)
    high = (1 << (dtype.bits - 1)) - 1
    top = Const(dtype, high, span=span)
    bottom = BinaryNode(dtype, Op.SUB, Const(dtype, -high, span=span), Const(dtype, 1, span=span), span=span)
    zero = Const(dtype, 0, span=span)
    upward = BinaryNode(
        U1,
        Op.LAND,
        BinaryNode(U1, Op.GT, b, zero, span=span),
        BinaryNode(U1, Op.GT, a, BinaryNode(dtype, Op.SUB, top, b, span=span), span=span),
        span=span,
    )
    downward = BinaryNode(
        U1,
        Op.LAND,
        BinaryNode(U1, Op.LT, b, zero, span=span),
        BinaryNode(U1, Op.LT, a, BinaryNode(dtype, Op.SUB, bottom, b, span=span), span=span),
        span=span,
    )
    total = BinaryNode(dtype, Op.ADD, a, b, span=span)
    return Select(dtype, upward, top, Select(dtype, downward, bottom, total, span=span), span=span)


def _saturating_sub(args: Sequence[Expr], span: Span) -> Expr:
    """`a - b` clamped to the type's range. The subtraction is only computed when it fits, as in `_saturating_add`."""
    a, b = args
    dtype = a.dtype
    zero = Const(dtype, 0, span=span)
    if dtype.kind is Kind.UINT:
        return Select(
            dtype, BinaryNode(U1, Op.LT, a, b, span=span), zero, BinaryNode(dtype, Op.SUB, a, b, span=span), span=span
        )
    high = (1 << (dtype.bits - 1)) - 1
    top = Const(dtype, high, span=span)
    bottom = Const(dtype, -high - 1, span=span)
    upward = BinaryNode(
        U1,
        Op.LAND,
        BinaryNode(U1, Op.LT, b, zero, span=span),
        BinaryNode(U1, Op.GT, a, BinaryNode(dtype, Op.ADD, top, b, span=span), span=span),
        span=span,
    )
    downward = BinaryNode(
        U1,
        Op.LAND,
        BinaryNode(U1, Op.GT, b, zero, span=span),
        BinaryNode(U1, Op.LT, a, BinaryNode(dtype, Op.ADD, bottom, b, span=span), span=span),
        span=span,
    )
    total = BinaryNode(dtype, Op.SUB, a, b, span=span)
    return Select(dtype, upward, top, Select(dtype, downward, bottom, total, span=span), span=span)


def _average(args: Sequence[Expr], span: Span) -> Expr:
    """The average of a and b rounded half up, floor((a + b + 1) / 2), as (a >> 1) + (b >> 1) + the odd bit of a | b:
    no intermediate sum exists, so it cannot overflow for any integer type."""
    a, b = args
    dtype = a.dtype
    one = Const(dtype, 1, span=span)
    halves = BinaryNode(
        dtype,
        Op.ADD,
        BinaryNode(dtype, Op.SHR, a, one, span=span),
        BinaryNode(dtype, Op.SHR, b, one, span=span),
        span=span,
    )
    rounding = BinaryNode(dtype, Op.AND, BinaryNode(dtype, Op.OR, a, b, span=span), one, span=span)
    return BinaryNode(dtype, Op.ADD, halves, rounding, span=span)


def _ceiling_division(args: Sequence[Expr], span: Span) -> Expr:
    """The quotient rounded up: floor(a / b) plus one when the remainder is nonzero. No target admits a native ceiling
    division, so this is the lowering everywhere. It never forms `a + b - 1` or negates `a`, so the only quotient that
    leaves the type is the signed minimum over -1, the one the floor division itself must refuse."""
    a, b = args
    dtype = a.dtype
    zero = Const(dtype, 0, span=span)
    remainder = BinaryNode(U1, Op.NE, BinaryNode(dtype, Op.MOD, a, b, span=span), zero, span=span)
    rounding = Select(dtype, remainder, Const(dtype, 1, span=span), zero, span=span)
    return BinaryNode(dtype, Op.ADD, BinaryNode(dtype, Op.DIV, a, b, span=span), rounding, span=span)


def _divide_checked(lower: Services, operands: Sequence[Expr], span: Span) -> None:
    """The guards of the division the ceiling quotient runs: a zero divisor, and the signed minimum over -1."""
    a, b = operands
    lower.checked(BinaryNode(a.dtype, Op.DIV, a, b, span=span))


def absolute_difference(args: Sequence[Expr], span: Span) -> Expr:
    """The magnitude of a - b. A signed pair is ordered by value, then both operands are read as their unsigned bits and
    subtracted modulo 2**bits: that difference is the exact magnitude, which fits the unsigned type."""
    a, b = args
    dtype = a.dtype
    if dtype.is_float:
        return Math(dtype, Fn.ABS, (BinaryNode(dtype, Op.SUB, a, b, span=span),), span=span)
    ordered = BinaryNode(U1, Op.GT, a, b, span=span)
    if dtype.kind is Kind.SINT:
        result = uint(dtype.bits)
        a, b = Truncate(result, a, span=span), Truncate(result, b, span=span)
        subtract = Op.WSUB
    else:
        result, subtract = dtype, Op.SUB
    return Select(
        result,
        ordered,
        BinaryNode(result, subtract, a, b, span=span),
        BinaryNode(result, subtract, b, a, span=span),
        span=span,
    )


def absolute_result(dtype: Dtype) -> Dtype:
    return ABSOLUTE_RESULT.get(dtype, dtype)


def _same(dtype: Dtype) -> Dtype:
    return dtype


def _exact(name: str, op: Op) -> Builder:
    """`a op b` on integers of one type, with the overflow checks of its `checked_*` form. Scalars and tiles alike."""

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        a, b = operands
        if a.dtype != b.dtype:
            raise CaptureError(span, f"`{name}` needs operands of one type, got {a.dtype} and {b.dtype}")
        return lower.checked(BinaryNode(_lanes(a.dtype, shape), op, a, b, span=span), explicit=True)

    return lowered


def _exact_negation(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`-a` with the overflow check of `checked_neg`: a signed minimum has no negation in its type."""
    (a,) = operands
    return lower.checked(UnaryNode(_lanes(a.dtype, shape), Op.NEG, a, span=span), explicit=True)


def _exact_shift(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`a << count` with the overflow checks of `checked_shl`. The count keeps its own integer type."""
    value, count = operands
    return lower.checked(BinaryNode(_lanes(value.dtype, shape), Op.SHL, value, count, span=span), explicit=True)


def _exact_cast(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`x` converted to the integer type that `to=` binds `I` to, with the range check of `checked_cast`."""
    dtype = lower.bound("I")
    if dtype is None:
        raise CaptureError(span, "`checked_cast` needs the integer type to convert to, given as `to=`")
    return lower.checked(Cast(_lanes(dtype, shape), operands[0], span=span), explicit=True)


def _lanewise(scalar: Lanes, packed_dtype: Dtype, result: Dtype) -> Lanes:
    """A packed word computed lane by lane: each lane is cut from its word as the lane type, the scalar operation runs
    on the lanes, and the results are packed into a word of `result`. A target without packed lanes runs it."""
    if packed_dtype.lane is None:
        raise TypeError(f"{packed_dtype} is not a packed word, so it has no lanes to compute")
    lane = packed_dtype.lane
    width = lane.bits

    def build(args: Sequence[Expr], span: Span) -> Expr:
        words = [Cast(U32, arg, span=span) for arg in args]
        placed = []
        for index in range(32 // width):
            shift = Const(U32, index * width, span=span)
            operands = [Truncate(lane, BinaryNode(U32, Op.SHR, word, shift, span=span), span=span) for word in words]
            value = Truncate(uint(width), scalar(operands, span), span=span)
            placed.append(BinaryNode(U32, Op.SHL, Cast(U32, value, span=span), shift, span=span))
        return Cast(result, reduce(lambda a, b: BinaryNode(U32, Op.OR, a, b, span=span), placed), span=span)

    return build


def _native(name: str, result: Dtype) -> Lanes:
    """The packed-lane instruction of a general function, printed under its general name for the operand type."""

    def build(args: Sequence[Expr], span: Span) -> Expr:
        return Intrinsic(result, f"general.{name}.{args[0].dtype}", tuple(args), span=span)

    return build


def _pick(name: str) -> Lanes:
    """The larger or smaller of two packed lanes: a compare and a select on the lane values."""
    op = Op.GT if name == "max" else Op.LT

    def build(args: Sequence[Expr], span: Span) -> Expr:
        a, b = args
        return Select(a.type, BinaryNode(U1, op, a, b, span=span), a, b, span=span)

    return build


def _extremum(name: str) -> Builder:
    """The larger or smaller of two numbers of one type. A float is the IR extremum, which propagates a NaN; an
    integer is a compare and a select, and a constant pair folds in Python."""
    pick_max = name == "max"
    fn, op = (Fn.MAXIMUM, Op.GT) if pick_max else (Fn.MINIMUM, Op.LT)
    keep = builtins.max if pick_max else builtins.min

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        a, b = operands
        if a.dtype != b.dtype:
            raise CaptureError(span, f"`{name}` needs operands of one type, got {a.dtype} and {b.dtype}")
        if isinstance(a, Const) and isinstance(b, Const) and a.dtype.is_py:
            return Const(a.dtype, keep(a.value, b.value), span=span)
        if a.dtype.is_float:
            return Math(_lanes(a.dtype, shape), fn, (a, b), span=span)
        a, b = lower.temporary(a), lower.temporary(b)
        comparison = lower.binary(op, a, b)
        if isinstance(comparison, Const):
            return lower.coerce(a if comparison.value else b, a.dtype)
        return Select(_lanes(a.dtype, shape), comparison, a, b, span=span)

    return lowered


def _identity(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """The operand itself: an unsigned integer is its own magnitude, and an integer is already whole."""
    return operands[0]


def _absolute_float(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """A float's magnitude is the IR's absolute value, which clears the sign bit; a constant is folded."""
    (x,) = operands
    if isinstance(x, Const):
        return Const(x.dtype, builtins.abs(x.value), span=span)
    return Math(_lanes(x.dtype, shape), Fn.ABS, (x,), span=span)


def _absolute_signed(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """A signed integer's magnitude: the negation where it is negative. A negation wraps (rule 12), so the minimum of
    its type is its own magnitude; `checked_abs` raises for it instead. A constant folds to the wrapped value."""
    (x,) = operands
    if isinstance(x, Const):
        value = builtins.abs(x.value)
        return Const(x.type, _wrap_signed(x.dtype, int(value)) if x.dtype.kind is Kind.SINT else value, span=span)
    return _select_negative(lower, x, span, lambda negation: negation)


def _exact_absolute(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`abs` with the overflow check of `checked_neg`: the minimum of a signed type raises, and a constant that does
    not fit raises before the kernel runs."""
    (x,) = operands
    if isinstance(x, Const):
        value = builtins.abs(x.value)
        if x.dtype.kind is Kind.SINT and not x.dtype.fits(value):
            raise ConstantOverflowError(span, f"abs({x.value}) does not fit {x.dtype}")
        return Const(x.type, value, span=span)
    return _select_negative(lower, x, span, lambda negation: lower.checked(negation, explicit=True))


def _select_negative(lower: Services, x: Expr, span: Span, check: Callable[[UnaryNode], Expr]) -> Expr:
    """`-x` where `x` is negative, else `x`, with the negation passed through `check`."""
    x = lower.temporary(x)  # the test, the negation and the select each read it
    negative = lower.binary(Op.LT, x, Const(PY_INT, 0, span=span))
    negated = check(UnaryNode(x.type, Op.NEG, x, span=span))
    return Select(x.type, negative, negated, x, span=span)


def _wrap_signed(dtype: Dtype, value: int) -> int:
    """`value` reduced to the signed range of `dtype` by two's complement, as the wrapping negation does."""
    modulus = 1 << dtype.bits
    return (value + modulus // 2) % modulus - modulus // 2


def _where(lower: Services, operands: tuple[Expr | None, ...], shape: Shape, span: Span) -> Expr:
    """The select of `x` where the condition holds, else `y`: the two values must be one type, and the operands arrive
    aligned and adopted to it, so a literal takes the type of the other value."""
    condition, x, y = operands
    assert condition is not None and x is not None and y is not None  # `where` takes three operands
    if condition.dtype != U1:
        raise CaptureError(span, f"`where` needs a u1 condition, got {condition.type}; compare with <, > or ==")
    if x.dtype != y.dtype:
        raise CaptureError(span, f"`where` branches have types {x.type} and {y.type}; convert one with .to(...)")
    return Select(_lanes(x.dtype, shape), condition, x, y, span=span)


def _round_float(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """Round to the nearest integer, ties to even, keeping the float type. A Python float is folded as Python rounds."""
    (x,) = operands
    if isinstance(x, Const) and x.dtype == PY_FLOAT:
        return Const(PY_FLOAT, float(builtins.round(x.value)), span=span)
    return Math(_lanes(x.dtype, shape), Fn.ROUND, (x,), span=span)


def _pack(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """Four 8-bit lanes, or two 16-bit lanes, into one word, the first lane lowest."""
    _scalars_only("pack", shape, span)
    lane = operands[0].dtype
    if len(operands) != 32 // lane.bits:
        raise CaptureError(span, f"pack takes {32 // lane.bits} {lane} lanes, got {len(operands)}")
    word: Expr | None = None
    for index, value in enumerate(operands):
        bits = lower.lane_bits(lower.coerce(value, lane), lane)
        part = lower.binary(Op.AND, bits, Const(U32, (1 << lane.bits) - 1, span=span))
        if index:
            part = lower.binary(Op.SHL, part, Const(U32, index * lane.bits, span=span))
        word = part if word is None else lower.binary(Op.OR, word, part)
    assert word is not None  # a packed word has at least two lanes
    return lower.convert(packed(lane), word)


def _unpack(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> tuple[Expr, ...]:
    """The lanes of a packed word, the first lane lowest, each as its lane type."""
    _scalars_only("unpack", shape, span)
    (word,) = operands
    lane = word.dtype.lane
    assert lane is not None  # the rows take only the packed integer words
    bits = lower.convert(U32, word)
    lanes: list[Expr] = []
    for index in range(word.dtype.lanes):
        part = bits if index == 0 else lower.binary(Op.SHR, bits, Const(U32, index * lane.bits, span=span))
        masked = lower.binary(Op.AND, part, Const(U32, (1 << lane.bits) - 1, span=span))
        lanes.append(lower.lane_value(masked, lane))
    return tuple(lanes)


BIT_SPREAD_OPERANDS = frozenset({U8, U16, U32})
WIDER = {U8: U16, U16: U32, U32: U64}
NARROWER = {U16: U8, U32: U16, U64: U32}
# The mask-and-shift steps of Morton codes from the bit-hacks page
# (https://graphics.stanford.edu/~seander/bithacks.html#InterleaveBMN), as (shift, mask) pairs. A spread widens an
# n-bit value to 2n bits by `x = (x | x << shift) & mask` for each step in order. A compaction, its inverse, takes the
# even bits of a 2n-bit word back into n bits by `x = (x | x >> shift) & mask` in order, and its first step has shift
# 0. Each table is keyed by the n-bit type.
BIT_SPREAD: dict[Dtype, tuple[tuple[int, int], ...]] = {
    U8: ((4, 0x0F0F), (2, 0x3333), (1, 0x5555)),
    U16: ((8, 0x00FF00FF), (4, 0x0F0F0F0F), (2, 0x33333333), (1, 0x55555555)),
    U32: (
        (16, 0x0000FFFF0000FFFF),
        (8, 0x00FF00FF00FF00FF),
        (4, 0x0F0F0F0F0F0F0F0F),
        (2, 0x3333333333333333),
        (1, 0x5555555555555555),
    ),
}
BIT_COMPACTION: dict[Dtype, tuple[tuple[int, int], ...]] = {
    U8: ((0, 0x5555), (1, 0x3333), (2, 0x0F0F), (4, 0x00FF)),
    U16: ((0, 0x55555555), (1, 0x33333333), (2, 0x0F0F0F0F), (4, 0x00FF00FF), (8, 0x0000FFFF)),
    U32: (
        (0, 0x5555555555555555),
        (1, 0x3333333333333333),
        (2, 0x0F0F0F0F0F0F0F0F),
        (4, 0x00FF00FF00FF00FF),
        (8, 0x0000FFFF0000FFFF),
        (16, 0x00000000FFFFFFFF),
    ),
}


def _bit_steps(lower: Services, x: Expr, steps: tuple[tuple[int, int], ...], spread: bool, span: Span) -> Expr:
    """`x` through each (shift, mask) step: a spread shifts it left and a compaction right, ORs the moved copy into it,
    and keeps the mask's bits."""
    direction = Op.SHL if spread else Op.SHR
    for shift, mask in steps:
        moved = lower.binary(direction, x, Const(x.dtype, shift, span=span))
        x = lower.binary(Op.AND, lower.binary(Op.OR, x, moved), Const(x.dtype, mask, span=span))
    return x


def _interleave_bits(lower: Services, operands: tuple[Expr, ...], _shape: Shape, span: Span) -> Expr:
    """`even` spread into the even bits of the wider type, and `odd` spread into the odd bits."""
    even, odd = operands
    if even.dtype != odd.dtype:
        raise CaptureError(span, f"`interleave_bits` needs operands of one type, got {even.dtype} and {odd.dtype}")
    wide = WIDER[even.dtype]
    spread = [_bit_steps(lower, lower.convert(wide, value), BIT_SPREAD[even.dtype], True, span) for value in operands]
    return lower.binary(Op.OR, spread[0], lower.binary(Op.SHL, spread[1], Const(wide, 1, span=span)))


def _deinterleave_bits(lower: Services, operands: tuple[Expr, ...], _shape: Shape, span: Span) -> tuple[Expr, ...]:
    """The even bits and the odd bits of the word, each compacted into the narrower type."""
    (word,) = operands
    narrow = NARROWER[word.dtype]
    odd = lower.binary(Op.SHR, word, Const(word.dtype, 1, span=span))
    return tuple(
        lower.convert(narrow, _bit_steps(lower, bits, BIT_COMPACTION[narrow], False, span)) for bits in (word, odd)
    )


def packed_rows[R](
    function: Callable[..., R],
    name: str,
    scalar: Lanes,
    *,
    native: frozenset[Dtype],
    result: Callable[[Dtype], Dtype] = _same,
) -> None:
    """The rows of a general function on packed words. Where the target has packed lanes and the operand type is in
    `native`, the lane instruction is the row; every target has the lane-by-lane sequence, which is the fallback.
    `krn.simd` registers its rows through this helper as well, so the lane rules have one copy."""
    for packed_dtype in PACKED:
        if packed_dtype in native:
            lane_instruction = _general(name, _native(name, result(packed_dtype)))
            compose(lane_instruction, Target, requires=PACKED_LANES, operands=frozenset({packed_dtype}))(function)
        lanewise = _general(name, _lanewise(scalar, packed_dtype, result(packed_dtype)))
        compose(lanewise, Target, operands=frozenset({packed_dtype}))(function)


@compose(_general("saturating_add", _saturating_add), Target, operands=INTEGERS)
@operation
def saturating_add[S: Scalar](a: S, b: S) -> S:
    """Sum clamped to the range of the type, per lane for packed words; signedness comes from the element type.

    .. versionadded:: 0.0.1

    Supported on (generated):
        NVIDIA: sm_80+ composed (13 instructions), 8 of 16 operand types native or refused
        Apple: apple_m1+ composed (13 instructions), 8 of 16 operand types native or refused
        AMD: gfx942+ composed (136 instructions), 4 of 16 operand types refused
        CPU: avx2+ composed (136 instructions), 4 of 16 operand types refused
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.saturating_add")


@compose(_general("saturating_sub", _saturating_sub), Target, operands=INTEGERS)
@operation
def saturating_sub[S: Scalar](a: S, b: S) -> S:
    """Difference clamped to the type's range, per lane for packed words; signedness comes from the element type.

    .. versionadded:: 0.0.1

    Supported on (generated):
        NVIDIA: sm_80+ composed (11 instructions), 8 of 16 operand types native or refused
        Apple: apple_m1+ composed (11 instructions), 8 of 16 operand types native or refused
        AMD: gfx942+ composed (136 instructions), 4 of 16 operand types refused
        CPU: avx2+ composed (136 instructions), 4 of 16 operand types refused
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.saturating_sub")


@overload
def abs_diff(a: i8x4, b: i8x4) -> u8x4: ...


@overload
def abs_diff(a: u8x4, b: u8x4) -> u8x4: ...


@overload
def abs_diff(a: i16x2, b: i16x2) -> u16x2: ...


@overload
def abs_diff(a: u16x2, b: u16x2) -> u16x2: ...


@overload
def abs_diff(a: i32, b: i32) -> u32: ...


@overload
def abs_diff(a: u32, b: u32) -> u32: ...


@overload
def abs_diff(a: i8, b: i8) -> u8: ...


@overload
def abs_diff(a: i16, b: i16) -> u16: ...


@overload
def abs_diff(a: i64, b: i64) -> u64: ...


@overload
def abs_diff(a: Integer, b: Integer) -> Integer: ...


@overload
def abs_diff[F: fp](a: F, b: F) -> F: ...


@compose(_general("abs_diff", absolute_difference), Target, operands=INTEGERS | FLOATS)
@operation
def abs_diff(a: Scalar, b: Scalar) -> Scalar:
    """Magnitude of a - b, exact: a signed pair gives an unsigned result of the same width, and packed signed lanes
    give unsigned lanes.

    .. versionadded:: 0.0.1

    Supported on (generated):
        NVIDIA: sm_80+ composed (8 instructions), 4 of 16 operand types native
        Apple: apple_m1+ composed (8 instructions), 5 of 16 operand types native or refused
        AMD: gfx942+ composed (136 instructions)
        CPU: avx2+ composed (136 instructions)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7.

    """
    intercepted_by_capture("math.abs_diff")


@compose(_general("avg", _average), Target, operands=INTEGERS)
@operation
def avg[S: Ordered | Packed](a: S, b: S) -> S:
    """Mean of a and b rounded half up, floor((a + b + 1) / 2), so no intermediate sum can overflow. Per lane for packed
    words; a signed lane rounds half up too, where NVIDIA's signed SIMD average rounds ties away from zero.

    .. versionadded:: 0.0.1

    Supported on (generated):
        NVIDIA: sm_80+ composed (8 instructions), 6 of 16 operand types native or refused
        Apple: apple_m1+ composed (6 instructions), 8 of 16 operand types native or refused
        AMD: gfx942+ composed (136 instructions), 4 of 16 operand types refused
        CPU: avx2+ composed (136 instructions), 4 of 16 operand types refused
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.avg")


@compose(_general("cdiv", _ceiling_division, guard=_divide_checked), Target, operands=INTEGERS)
@operation
def cdiv[I: Integer](a: I, b: I | int) -> I:
    """The smallest integer not below a / b, exact for every value of the type and for either sign.

    A zero divisor raises ZeroDivisionError, and a quotient outside the type raises OverflowError, which only the
    signed minimum divided by -1 does.
    """
    quotient = a // b
    return quotient + where(a % b != 0, b // b, b - b)


@overload
def checked_add[I: Integer](a: I, b: I | int) -> I: ...


@overload
def checked_add[I: Integer, D: Rank](a: Tile[I, D], b: Tile[I, D]) -> Tile[I, D]: ...


@overload
def checked_add[I: Integer, D: Rank](a: Tile[I, D], b: I | int) -> Tile[I, D]: ...


@compose(_exact("checked_add", Op.ADD), Target, operands=INTEGERS)
@operation
def checked_add[I: Integer](a: I | Tile[I], b: I | int | Tile[I]) -> I | Tile[I]:
    """Sum of two integers of one type, raising OverflowError when it leaves the type. This is the explicit form: the
    plain `+` wraps modulo 2**bits and never raises on overflow. Elementwise on tiles.
    """
    intercepted_by_capture("math.checked_add")


@overload
def checked_sub[I: Integer](a: I, b: I | int) -> I: ...


@overload
def checked_sub[I: Integer, D: Rank](a: Tile[I, D], b: Tile[I, D]) -> Tile[I, D]: ...


@overload
def checked_sub[I: Integer, D: Rank](a: Tile[I, D], b: I | int) -> Tile[I, D]: ...


@compose(_exact("checked_sub", Op.SUB), Target, operands=INTEGERS)
@operation
def checked_sub[I: Integer](a: I | Tile[I], b: I | int | Tile[I]) -> I | Tile[I]:
    """Difference of two integers of one type, raising OverflowError when it leaves the type. The explicit form of `-`,
    which wraps modulo 2**bits. Elementwise on tiles."""
    intercepted_by_capture("math.checked_sub")


@overload
def checked_mul[I: Integer](a: I, b: I | int) -> I: ...


@overload
def checked_mul[I: Integer, D: Rank](a: Tile[I, D], b: Tile[I, D]) -> Tile[I, D]: ...


@overload
def checked_mul[I: Integer, D: Rank](a: Tile[I, D], b: I | int) -> Tile[I, D]: ...


@compose(_exact("checked_mul", Op.MUL), Target, operands=INTEGERS)
@operation
def checked_mul[I: Integer](a: I | Tile[I], b: I | int | Tile[I]) -> I | Tile[I]:
    """Product of two integers of one type, raising OverflowError when it leaves the type. The explicit form of `*`,
    which wraps modulo 2**bits. Elementwise on tiles."""
    intercepted_by_capture("math.checked_mul")


@overload
def checked_neg[I: Integer](a: I) -> I: ...


@overload
def checked_neg[I: Integer, D: Rank](a: Tile[I, D]) -> Tile[I, D]: ...


@compose(_exact_negation, Target, operands=INTEGERS)
@operation
def checked_neg[I: Integer](a: I | Tile[I]) -> I | Tile[I]:
    """Negation of an integer, raising OverflowError for the minimum of a signed type, which has no negation in its
    type. The explicit form of unary `-`, which wraps modulo 2**bits. Elementwise on tiles."""
    intercepted_by_capture("math.checked_neg")


@overload
def checked_shl[I: Integer, J: Integer](a: I, count: J | int) -> I: ...


@overload
def checked_shl[I: Integer, J: Integer, D: Rank](a: Tile[I, D], count: Tile[J, D]) -> Tile[I, D]: ...


@overload
def checked_shl[I: Integer, J: Integer, D: Rank](a: Tile[I, D], count: J | int) -> Tile[I, D]: ...


@compose(_exact_shift, Target, operands=INTEGERS | {PY_INT})
@operation
def checked_shl[I: Integer, J: Integer](a: I | Tile[I], count: J | int | Tile[J]) -> I | Tile[I]:
    """`a << count` raising OverflowError when a count of the width or more shifts a nonzero value, or when a set bit
    leaves the type. A negative count is read as its unsigned value, so it counts as the width or more. The explicit
    form of `<<`, which gives zero for such a count and wraps modulo 2**bits. Elementwise on tiles."""
    intercepted_by_capture("math.checked_shl")


@overload
def checked_cast[I: Integer, J: Integer](x: J, to: type[I]) -> I: ...


@overload
def checked_cast[I: Integer, J: Integer, D: Rank](x: Tile[J, D], to: type[I]) -> Tile[I, D]: ...


@compose(_exact_cast, Target, operands=INTEGERS)
@operation
def checked_cast[I: Integer](x: Integer | Tile[Integer], to: type[I]) -> I | Tile[I]:
    """The integer `x` in the integer type `to`, raising OverflowError when it does not fit: 300 raises in `u8`, where
    `.to(T.u8)` keeps the low bits and gives 44. Elementwise on tiles."""
    intercepted_by_capture("math.checked_cast")


@overload
def max[S: Ordered | Packed, D: Rank](a: Tile[S, D], b: Tile[S, D], *more: Tile[S, D]) -> Tile[S, D]: ...


@overload
def max[S: Ordered | Packed, D: Rank](a: Tile[S, D], b: S, *more: S) -> Tile[S, D]: ...


@overload
def max[S: Ordered | Packed, D: Rank](a: S, b: Tile[S, D], *more: Tile[S, D]) -> Tile[S, D]: ...


@overload
def max[S: Ordered | Packed](a: S, b: S, *more: S) -> S: ...


@compose(_extremum("max"), Target, operands=NUMBERS | HALF)
@operation
def max[S: Ordered | Packed](a: S | Tile[S], b: S | Tile[S], *more: S | Tile[S]) -> S | Tile[S]:
    """Largest of two or more operands, elementwise on tiles: per lane for packed words, NaN-propagating for floats.
    Invalid lanes (outside the tensor) stay invalid and never win. Inside a kernel the builtin `max` is the same
    operation; outside one it is Python's `max`. For two zeros of different sign the sign of the result is unspecified.

    Supported on (generated):
        NVIDIA: sm_80+ native, 8 of 16 operand types composed
        Apple: apple_m1+ composed (2 instructions), 8 of 16 operand types native or refused
        AMD: gfx942+ composed (136 instructions), 4 of 16 operand types native
        CPU: avx2+ composed (136 instructions), 4 of 16 operand types native
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.max")


@overload
def min[S: Ordered | Packed](a: S, b: S, *more: S) -> S: ...


@overload
def min[S: Ordered | Packed, D: Rank](a: Tile[S, D], b: Tile[S, D], *more: Tile[S, D]) -> Tile[S, D]: ...


@overload
def min[S: Ordered | Packed, D: Rank](a: Tile[S, D], b: S, *more: S) -> Tile[S, D]: ...


@overload
def min[S: Ordered | Packed, D: Rank](a: S, b: Tile[S, D], *more: Tile[S, D]) -> Tile[S, D]: ...


@compose(_extremum("min"), Target, operands=NUMBERS | HALF)
@operation
def min[S: Ordered | Packed](a: S | Tile[S], b: S | Tile[S], *more: S | Tile[S]) -> S | Tile[S]:
    """Smallest of two or more operands, elementwise on tiles: per lane for packed words, NaN-propagating for floats.
    Inside a kernel the builtin `min` is the same operation; outside one it is Python's `min`. For two zeros of
    different sign the sign of the result is unspecified."""
    intercepted_by_capture("math.min")


@overload
def pack(a: i8, b: i8, c: i8, d: i8) -> i8x4: ...


@overload
def pack(a: u8, b: u8, c: u8, d: u8) -> u8x4: ...


@overload
def pack(a: i16, b: i16) -> i16x2: ...


@overload
def pack(a: u16, b: u16) -> u16x2: ...


@compose(_pack, Target, operands=EIGHT_BIT)
@compose(_pack, Target, operands=SIXTEEN_BIT)
@operation
def pack(a: Integer, b: Integer, c: Integer | None = None, d: Integer | None = None) -> Packed:
    """Four 8-bit lanes, or two 16-bit lanes, into one word, the first lane lowest.

    Supported on (generated):
        Native on every target
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.pack")


@overload
def unpack(x: i8x4) -> tuple[i8, i8, i8, i8]: ...


@overload
def unpack(x: u8x4) -> tuple[u8, u8, u8, u8]: ...


@overload
def unpack(x: i16x2) -> tuple[i16, i16]: ...


@overload
def unpack(x: u16x2) -> tuple[u16, u16]: ...


@compose(_unpack, Target, operands=PACKED)
@operation
def unpack(x: Packed) -> tuple[Integer, ...]:
    """The lanes of a packed word, the first lane lowest; `x.lanes` reads the same lanes.

    Supported on (generated):
        Native on every target
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.unpack")


@overload
def interleave_bits(even: u8, odd: u8) -> u16: ...


@overload
def interleave_bits(even: u16, odd: u16) -> u32: ...


@overload
def interleave_bits(even: u32, odd: u32) -> u64: ...


@overload
def interleave_bits[D: Rank](even: Tile[u8, D], odd: Tile[u8, D]) -> Tile[u16, D]: ...


@overload
def interleave_bits[D: Rank](even: Tile[u16, D], odd: Tile[u16, D]) -> Tile[u32, D]: ...


@overload
def interleave_bits[D: Rank](even: Tile[u32, D], odd: Tile[u32, D]) -> Tile[u64, D]: ...


@compose(_interleave_bits, Target, operands=BIT_SPREAD_OPERANDS)
@operation
def interleave_bits(
    even: u8 | u16 | u32 | Tile[u8] | Tile[u16] | Tile[u32],
    odd: u8 | u16 | u32 | Tile[u8] | Tile[u16] | Tile[u32],
) -> u16 | u32 | u64 | Tile[u16] | Tile[u32] | Tile[u64]:
    """Bit 2i of the result is bit i of `even`, and bit 2i+1 is bit i of `odd`: the Morton (Z-order) key of two
    coordinates. Each u8 pair gives a u16, each u16 pair a u32 and each u32 pair a u64, on scalars and tiles alike.
    Every bit pattern is in the domain, so there are no ties and no NaN. `deinterleave_bits` is the inverse.

    Supported on:
        every target: each operand is widened and spread with the shift, or and mask steps of Morton codes, and the
        odd one shifts into place. No target has a faster row, since PTX and GCN have no bit-deposit instruction and
        Apple's `air.interleave` is not lowered by the M4 Pro's compiler, so Apple takes this route too

    """
    intercepted_by_capture("math.interleave_bits")


@overload
def deinterleave_bits(x: u16) -> tuple[u8, u8]: ...


@overload
def deinterleave_bits(x: u32) -> tuple[u16, u16]: ...


@overload
def deinterleave_bits(x: u64) -> tuple[u32, u32]: ...


@overload
def deinterleave_bits[D: Rank](x: Tile[u16, D]) -> tuple[Tile[u8, D], Tile[u8, D]]: ...


@overload
def deinterleave_bits[D: Rank](x: Tile[u32, D]) -> tuple[Tile[u16, D], Tile[u16, D]]: ...


@overload
def deinterleave_bits[D: Rank](x: Tile[u64, D]) -> tuple[Tile[u32, D], Tile[u32, D]]: ...


@compose(_deinterleave_bits, Target, operands=frozenset({U16, U32, U64}))
@operation
def deinterleave_bits(
    x: u16 | u32 | u64 | Tile[u16] | Tile[u32] | Tile[u64],
) -> (
    tuple[u8, u8]
    | tuple[u16, u16]
    | tuple[u32, u32]
    | tuple[Tile[u8], Tile[u8]]
    | tuple[Tile[u16], Tile[u16]]
    | tuple[Tile[u32], Tile[u32]]
):
    """The even bits and the odd bits of `x` as a pair: element 0 holds bits 0, 2, 4, ... and element 1 holds bits 1, 3,
    5, ..., each in the narrower type. A u16 gives two u8, a u32 two u16 and a u64 two u32, on scalars and tiles alike.
    The inverse of `interleave_bits`, and every bit pattern is in the domain.

    Supported on:
        every target: the compaction that undoes the spread of `interleave_bits`, in shift, or and mask steps; Apple's
        `air.deinterleave` is not lowered by the M4 Pro's compiler, so Apple takes this route too

    """
    intercepted_by_capture("math.deinterleave_bits")


BIT_FIELD_OPERANDS = frozenset({U32, I32, U64, I64, PY_INT})
BIT_INSERT_OPERANDS = frozenset({U32, U64, PY_INT})
BIT_WORD_OPERANDS = frozenset({U32, PY_INT})
DOT_OPERANDS = frozenset({I32, U32, PY_INT})


def _typed_first(name: str, operands: tuple[Expr, ...], span: Span) -> Dtype:
    """The type of the first operand, which a bit or dot function takes from its typed operand: a literal has none."""
    dtype = operands[0].dtype
    if dtype is PY_INT:
        raise CaptureError(span, f"`{name}` takes a typed integer as its first operand: convert it with .to(...)")
    return dtype


def _bit_row(name: str, values: int) -> Builder:
    """A bit function over scalars, lowered to its `bits` row, which the printer spells on every target that lowers it.
    The first `values` operands take the type of the first operand; the rest are u32 positions or the table."""

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        _scalars_only(name, shape, span)
        dtype = _typed_first(name, operands, span)
        held = tuple(lower.coerce(op, dtype if index < values else U32) for index, op in enumerate(operands))
        return Intrinsic(dtype, f"bits.{name}", held, span=span)

    return lowered


def _field(dtype: Dtype, value: Expr, pos: int, length: int, span: Span) -> Expr:
    """`length` bits of `value` from bit `pos`, sign-extended for a signed type: the `bits.bfe` row."""
    return Intrinsic(dtype, "bits.bfe", (value, Const(U32, pos, span=span), Const(U32, length, span=span)), span=span)


def _dot_native(name: str) -> Builder:
    """The NVIDIA dot product of three operands of one type: a `simd` row the NVVM printer spells idp4a or idp2a."""

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        _scalars_only(name, shape, span)
        dtype = _typed_first(name, operands, span)
        return Intrinsic(dtype, f"simd.{name}", tuple(lower.coerce(op, dtype) for op in operands), span=span)

    return lowered


def _dot_software(name: str, width: int, count: int, start: int) -> Builder:
    """`c` plus `count` products: a `width`-bit field of `a` times an 8-bit field of `b` from byte `start` on.
    Each field is read by `bits.bfe`, which extends it by the signedness of the type, and the sums wrap at the width."""

    def lowered(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
        _scalars_only(name, shape, span)
        dtype = _typed_first(name, operands, span)
        a, b, c = (lower.coerce(op, dtype) for op in operands)
        total = c
        for i in range(count):
            product = lower.binary(
                Op.MUL, _field(dtype, a, width * i, width, span), _field(dtype, b, 8 * (i + start), 8, span)
            )
            total = lower.binary(Op.ADD, total, product)
        return total

    return lowered


@compose(_bit_row("bfe", 1), NV, AMD, Apple, CPU, operands=BIT_FIELD_OPERANDS)
@missing(instead="bfe takes a u32, i32, u64 or i64 operand: convert the operand with .to(...) to one of those types")
@declaration
def bfe[T: Integer](x: T, pos: u32, length: u32) -> T:
    """Bit field extract: `length` bits of `x` from bit `pos`, sign-extended for a signed type.

    Supported on (generated):
        NVIDIA: sm_80+ composed
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.bfe")


@compose(_bit_row("bfi", 2), NV, AMD, Apple, CPU, operands=BIT_INSERT_OPERANDS)
@missing(instead="bfi takes u32 or u64 operands: convert them with .to(u32) or .to(u64)")
@declaration
def bfi[T: Integer](insert: T, base: T, pos: u32, length: u32) -> T:
    """Bit field insert: the low `length` bits of `insert` placed at bit `pos` of `base`.

    Supported on (generated):
        NVIDIA: sm_80+ composed
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.bfi")


@compose(_bit_row("byte_perm", 2), NV, AMD, Apple, CPU, operands=BIT_WORD_OPERANDS)
@missing(instead="byte_perm takes u32 operands: convert them with .to(u32)")
@declaration
def byte_perm(x: u32, y: u32, selector: u32) -> u32:
    """Byte permute: each result byte selects one of the eight bytes of `x` and `y` by the nibbles of `selector`.

    Supported on (generated):
        NVIDIA: sm_80+ composed
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.byte_perm")


@compose(_bit_row("funnelshift_l", 2), NV, AMD, Apple, CPU, operands=BIT_WORD_OPERANDS)
@missing(instead="funnelshift_l takes u32 operands: convert them with .to(u32)")
@declaration
def funnelshift_l(lo: u32, hi: u32, shift: u32) -> u32:
    """The high word of `hi:lo` shifted left, with the shift taken modulo 32.

    Supported on (generated):
        NVIDIA: sm_80+ native
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.funnelshift_l")


@compose(_bit_row("funnelshift_lc", 2), NV, AMD, Apple, CPU, operands=BIT_WORD_OPERANDS)
@missing(instead="funnelshift_lc takes u32 operands: convert them with .to(u32)")
@declaration
def funnelshift_lc(lo: u32, hi: u32, shift: u32) -> u32:
    """The high word of `hi:lo` shifted left, with the shift clamped to 32.

    Supported on (generated):
        NVIDIA: sm_80+ native
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.funnelshift_lc")


@compose(_bit_row("funnelshift_r", 2), NV, AMD, Apple, CPU, operands=BIT_WORD_OPERANDS)
@missing(instead="funnelshift_r takes u32 operands: convert them with .to(u32)")
@declaration
def funnelshift_r(lo: u32, hi: u32, shift: u32) -> u32:
    """The low word of `hi:lo` shifted right, with the shift taken modulo 32.

    Supported on (generated):
        NVIDIA: sm_80+ native
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.funnelshift_r")


@compose(_bit_row("funnelshift_rc", 2), NV, AMD, Apple, CPU, operands=BIT_WORD_OPERANDS)
@missing(instead="funnelshift_rc takes u32 operands: convert them with .to(u32)")
@declaration
def funnelshift_rc(lo: u32, hi: u32, shift: u32) -> u32:
    """The low word of `hi:lo` shifted right, with the shift clamped to 32.

    Supported on (generated):
        NVIDIA: sm_80+ native
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.funnelshift_rc")


@compose(_bit_row("lop3", 3), NV, AMD, Apple, CPU, operands=BIT_WORD_OPERANDS)
@missing(instead="lop3 takes u32 operands and a capture-time integer table: pass the table as an integer literal")
@declaration
def lop3(a: u32, b: u32, c: u32, table: int) -> u32:
    """Any bitwise function of `a`, `b` and `c`, chosen by the capture-time integer `table`: its low eight bits give the
    result bit for each combination of the three input bits.

    Supported on (generated):
        NVIDIA: sm_80+ composed
        Apple: apple_m1+ composed
        AMD: gfx942+ composed
        CPU: avx2+ composed
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0.

    """
    intercepted_by_capture("math.lop3")


@compose(_dot_native("dp4a"), NV, operands=DOT_OPERANDS)
@compose(_dot_software("dp4a", 8, 4, 0), AMD, Apple, CPU, operands=DOT_OPERANDS)
@missing(instead="dp4a takes i32 or u32 operands: convert them with .to(i32) or .to(u32)")
@declaration
def dp4a[T: Integer](a: T, b: T, c: T) -> T:
    """`c` plus the sum of four byte products of `a` and `b`, signed for i32 and unsigned for u32; wraps at the width.

    Supported on:
        NVIDIA: the `dp4a` instruction; AMD, Apple and CPU: four `bfe` byte products; intel refused

    """
    native_only("math.dp4a")


@compose(_dot_native("dp2a_lo"), NV, operands=DOT_OPERANDS)
@compose(_dot_software("dp2a_lo", 16, 2, 0), AMD, Apple, CPU, operands=DOT_OPERANDS)
@missing(instead="dp2a_lo takes i32 or u32 operands: convert them with .to(i32) or .to(u32)")
@declaration
def dp2a_lo[T: Integer](a: T, b: T, c: T) -> T:
    """`c` plus the two products of the 16-bit halves of `a` with bytes 0 and 1 of `b`, wrapping at the width.

    Supported on:
        NVIDIA: the `dp2a.lo` instruction; AMD, Apple and CPU: two `bfe` products; intel refused

    """
    native_only("math.dp2a_lo")


@compose(_dot_native("dp2a_hi"), NV, operands=DOT_OPERANDS)
@compose(_dot_software("dp2a_hi", 16, 2, 2), AMD, Apple, CPU, operands=DOT_OPERANDS)
@missing(instead="dp2a_hi takes i32 or u32 operands: convert them with .to(i32) or .to(u32)")
@declaration
def dp2a_hi[T: Integer](a: T, b: T, c: T) -> T:
    """`c` plus the two products of the 16-bit halves of `a` with bytes 2 and 3 of `b`, wrapping at the width.

    Supported on:
        NVIDIA: the `dp2a.hi` instruction; AMD, Apple and CPU: two `bfe` products; intel refused

    """
    native_only("math.dp2a_hi")


@overload
def morton2(x: u8, y: u8) -> u16: ...


@overload
def morton2(x: u16, y: u16) -> u32: ...


@overload
def morton2(x: u32, y: u32) -> u64: ...


@overload
def morton2[D: Rank](x: Tile[u8, D], y: Tile[u8, D]) -> Tile[u16, D]: ...


@overload
def morton2[D: Rank](x: Tile[u16, D], y: Tile[u16, D]) -> Tile[u32, D]: ...


@overload
def morton2[D: Rank](x: Tile[u32, D], y: Tile[u32, D]) -> Tile[u64, D]: ...


@compose(_interleave_bits, Target, operands=BIT_SPREAD_OPERANDS)
@operation
def morton2(
    x: u8 | u16 | u32 | Tile[u8] | Tile[u16] | Tile[u32],
    y: u8 | u16 | u32 | Tile[u8] | Tile[u16] | Tile[u32],
) -> u16 | u32 | u64 | Tile[u16] | Tile[u32] | Tile[u64]:
    """The Morton (Z-order) key of the coordinates `x` and `y`: their bits interleaved with `x` in the even bits, so
    keys close in 2-D stay close in memory. The same as `interleave_bits(x, y)`, which it shares its builder with.

    Supported on:
        every target: the same route as `interleave_bits`

    """
    intercepted_by_capture("math.morton2")


def _sqrt(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.SQRT, operands, span=span)


def _floor(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.FLOOR, operands, span=span)


def _ceil(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.CEIL, operands, span=span)


def _trunc(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.TRUNC, operands, span=span)


def _recip(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.RECIPROCAL, operands, span=span)


def _rsqrt(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.RSQRT, operands, span=span)


def _div(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    x, y = operands
    return BinaryNode(_lanes(x.dtype, shape), Op.DIV, x, y, span=span)


def _isnan(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    x = operands[0]
    return BinaryNode(_lanes(U1, shape), Op.NE, x, x, span=span)


def _isfinite(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """`x - x` is zero for a finite x and NaN for an infinite or NaN one, so it is zero exactly when x is finite."""
    x = operands[0]
    difference = BinaryNode(_lanes(x.dtype, shape), Op.SUB, x, x, span=span)
    return BinaryNode(_lanes(U1, shape), Op.EQ, difference, Const(x.dtype, 0.0, span=span), span=span)


def _fma(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.FMA, operands, span=span)


def _fma_half(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """A half-precision fused multiply-add: the native instruction, which rounds once."""
    return Intrinsic(_lanes(operands[0].dtype, shape), "fma", operands, span=span)


def _ldexp(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """The rows admit each position's type from one set, so each position is checked here by name."""
    x, exponent = operands
    if x.dtype not in (F32, F64):
        raise CaptureError(span, f"ldexp needs an f32 or f64 x, got {x.dtype}; convert it with .to(T.f32)")
    if exponent.dtype != I32:
        raise CaptureError(span, f"ldexp takes an i32 exponent, got {exponent.dtype}: convert it with .to(T.i32)")
    return Intrinsic(_lanes(x.dtype, shape), "ldexp", (x, exponent), span=span)


_elementwise = FloatFamily("elementwise", NV, Apple)


@Rounded
@_elementwise
@native(Apple, air={F16: "libm.sqrt"})
@compose(_sqrt, CPU, operands=frozenset({F16}))  # the root instruction of the type, which rounds once
@compose(_sqrt, NV, Apple, CPU, operands=FLOAT32_64)
@operation
def sqrt[F: fp](x: F) -> F:
    """IEEE square root; a domain error returns NaN, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (sqrt needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.sqrt")


@specialize(sqrt, AMD, Intel, operands=frozenset({F32}))
def _sqrt_composed_row[F: fp](x: F) -> F:
    return sqrt_composed(x)


@RoundedQuotient
@operation
def add[X: ℝ](x: X, y: X) -> X:
    """The sum `x + y` in the type of the operands, rounded to the side `rounding` names.

    `add(x, y)` is `x + y`. With `T.rd`, `T.ru` or `T.rz` a float sum that is inexact goes down, up or toward zero:
    NVIDIA prints its rounded instruction for `f32`, and every other float type and target composes the sum from its
    exact error. An exact zero sum is -0 toward minus infinity unless both operands are +0."""
    return x + y


@RoundedQuotient
@operation
def sub[X: ℝ](x: X, y: X) -> X:
    """The difference `x - y` in the type of the operands, rounded to the side `rounding` names, as `add` is."""
    return x - y


@RoundedQuotient
@operation
def mul[X: ℝ](x: X, y: X) -> X:
    """The product `x * y` in the type of the operands, rounded to the side `rounding` names.

    `mul(x, y)` is `x * y`. A directed mode composes the product from its exact error where no rounded instruction
    exists; a nonzero result below the smallest normal is not handled yet (directed.py)."""
    return x * y


@Classified
@selects_by("classes", Class, classified.is_, lambda classes: {"word": Class(classes).value})
@missing(instead="pass the classes as a constant of krn.types, as in is_(x, T.nan)")
@declaration
def is_[S: Scalar](x: S) -> u1:
    """Whether `x` is in one of the IEEE 754 classes `classes` names: `is_(x, T.nan | T.inf)`.

    `classes` is a constant of `krn.types`: `T.nan`, `T.inf`, `T.normal`, `T.subnormal`, `T.zero`, their unions
    `T.finite`, `T.negative` and `T.positive`, and any of them joined with `|`, met with `&` or complemented with `~`.
    The test reads the bits of the value: one unsigned comparison or 2 for each run of neighboring classes, exact on a
    device whose arithmetic reads a subnormal as zero. An integer is zero or normal. Elementwise on tiles."""
    intercepted_by_capture("math.is_")


@Analytic
@_libm
@native(Apple, air={F16: "libm.exp"})
@operation
def exp[F: fp](x: F) -> F:
    """IEEE exponential; overflow returns infinity, never an exception.

    Measured on the CPU host (neon), sampled: 0.514 ULP worst over 8,773,664 finite results of the f32 patterns.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (exp needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return exp2(x * 1.4426950408889634)


@Analytic
@_libm
@native(Apple, air={F16: "libm.exp2"})
@operation
def exp2[F: fp](x: F) -> F:
    """IEEE base-two exponential; overflow returns infinity, never an exception.

    Measured on the CPU host (neon), sampled: 0.514 ULP worst over 8,813,569 finite results of the f32 patterns.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (exp2 needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.exp2")


@Analytic
@_libm
@native(Apple, air={F16: "libm.log"})
@operation
def log[F: fp](x: F) -> F:
    """Natural logarithm; zero gives minus infinity, a negative argument and NaN give NaN, and infinity gives infinity.

    Measured on the CPU host (neon), sampled: 0.554 ULP worst over 8,323,071 finite results of the f32 patterns; the
    x86 host of the card (avx2, glibc's logf), by the same sweep: 0.808 ULP.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (log needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return log2(x) * 0.6931471805599453


@Analytic
@_libm
@native(Apple, air={F16: "libm.log2"})
@operation
def log2[F: fp](x: F) -> F:
    """Base-two logarithm; zero gives minus infinity, a negative argument and NaN give NaN, and infinity gives infinity.

    Measured on the CPU host (neon), sampled: 0.500 ULP worst over 8,323,071 finite results of the f32 patterns.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (log2 needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.log2")


@Analytic
@_libm
@native(Apple, air={F16: "libm.log10"})
@operation
def log10[F: fp](x: F) -> F:
    """Base-ten logarithm; zero gives minus infinity, a negative argument and NaN give NaN, and infinity gives infinity.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (log10 needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return log2(x) * 0.3010299956639812


@operation
def _native_row[F: fp](x: F) -> F:
    """The printed row of the operation whose body calls it, on the operands it gets: a composed body keeps the native
    form below its bound through this, so it never calls its own operation."""
    intercepted_by_capture("krn.math._native_row")


@kernel
def _pow2(n):
    """2**n for an integer tile 0 <= n <= 127, the product of the powers of two named by its bits (exact)."""
    p = where((n & 1) == 1, f32(2.0), f32(1.0))
    p = p * where((n & 2) == 2, f32(4.0), f32(1.0))
    p = p * where((n & 4) == 4, f32(16.0), f32(1.0))
    p = p * where((n & 8) == 8, f32(256.0), f32(1.0))
    p = p * where((n & 16) == 16, f32(65536.0), f32(1.0))
    p = p * where((n & 32) == 32, f32(4294967296.0), f32(1.0))
    return p * where((n & 64) == 64, f32(1.8446744073709552e19), f32(1.0))


@kernel
def _word(k, r0, r1, r2, r3, r4, r5, r6):
    """Word k of the product Q, least significant first (k < 0 and k > 6 read as zero)."""
    return where(
        k < 0,
        0,
        where(
            k == 0,
            r0,
            where(
                k == 1,
                r1,
                where(k == 2, r2, where(k == 3, r3, where(k == 4, r4, where(k == 5, r5, where(k == 6, r6, 0))))),
            ),
        ),
    )


@kernel
def _window(p, r0, r1, r2, r3, r4, r5, r6):
    """The 32 bits of Q at positions p .. p+31 (positions below zero read as zero)."""
    w = p >> 5
    o = (p & 31).to(u32)
    lo = _word(w, r0, r1, r2, r3, r4, r5, r6) >> o
    hi = where(o == 0, 0, _word(w + 1, r0, r1, r2, r3, r4, r5, r6) << (32 - o))
    return lo | hi


@kernel
def _two_prod[F: fp](a: F, b: F | float) -> tuple[F, F]:
    """The rounded product of a and b and its exact error (Veltkamp's split, then Dekker's product)."""
    c = 4097.0 * a
    ah = c - (c - a)
    al = a - ah
    d = 4097.0 * b
    bh = d - (d - b)
    bl = b - bh
    p = a * b
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@kernel
def _clz32(x):
    """The number of leading zero bits of a 32-bit word, by halving the shift (the reduction never reads zero)."""
    y = where(x >> 16 == 0, x << 16, x)
    n = where(x >> 16 == 0, u32(16), u32(0))
    n = n + where(y >> 24 == 0, u32(8), u32(0))
    y = where(y >> 24 == 0, y << 8, y)
    n = n + where(y >> 28 == 0, u32(4), u32(0))
    y = where(y >> 28 == 0, y << 4, y)
    n = n + where(y >> 30 == 0, u32(2), u32(0))
    y = where(y >> 30 == 0, y << 2, y)
    return n + where(y >> 31 == 0, u32(1), u32(0))


@kernel
def _reduce[F: fp](ax: F) -> tuple[u32, F, F]:
    """The quadrant n mod 4 and the remainder r = rhi + rlo of ax >= 2**13, with ax = n*pi/2 + r and |r| <= pi/4."""
    y = ax
    big = y >= f32(1.8446744073709552e19)
    big_e = where(big, i32(64), i32(0))
    y = where(big, y * 5.421010862427522e-20, y)
    big = y >= f32(4294967296.0)
    big_e = big_e + where(big, i32(32), i32(0))
    y = where(big, y * 2.3283064365386963e-10, y)
    big = y >= f32(65536.0)
    big_e = big_e + where(big, i32(16), i32(0))
    y = where(big, y * 1.52587890625e-05, y)
    big = y >= f32(256.0)
    big_e = big_e + where(big, i32(8), i32(0))
    y = where(big, y * 0.00390625, y)
    big = y >= f32(16.0)
    big_e = big_e + where(big, i32(4), i32(0))
    y = where(big, y * 0.0625, y)
    big = y >= f32(4.0)
    big_e = big_e + where(big, i32(2), i32(0))
    y = where(big, y * 0.25, y)
    big = y >= f32(2.0)
    big_e = big_e + where(big, i32(1), i32(0))
    y = where(big, y * 0.5, y)
    m = (y * 8388608.0).to(u32)
    mq = m.to(u64)
    p5 = mq * 0x3C439041
    p4 = mq * 0xDB629599
    p3 = mq * 0xF534DDC0
    p2 = mq * 0xFC2757D1
    p1 = mq * 0x4E441529
    p0 = mq * 0xA2F9836E
    r0 = (p5 & 0xFFFFFFFF).to(u32)
    acc = (p5 >> 32) + (p4 & 0xFFFFFFFF)
    r1 = (acc & 0xFFFFFFFF).to(u32)
    acc = (p4 >> 32) + (p3 & 0xFFFFFFFF) + (acc >> 32)
    r2 = (acc & 0xFFFFFFFF).to(u32)
    acc = (p3 >> 32) + (p2 & 0xFFFFFFFF) + (acc >> 32)
    r3 = (acc & 0xFFFFFFFF).to(u32)
    acc = (p2 >> 32) + (p1 & 0xFFFFFFFF) + (acc >> 32)
    r4 = (acc & 0xFFFFFFFF).to(u32)
    acc = (p1 >> 32) + (p0 & 0xFFFFFFFF) + (acc >> 32)
    r5 = (acc & 0xFFFFFFFF).to(u32)
    r6 = ((p0 >> 32) + (acc >> 32)).to(u32)
    s = 215 - big_e
    n_int = _window(s, r0, r1, r2, r3, r4, r5, r6) & 3
    rnd = _window(s - 1, r0, r1, r2, r3, r4, r5, r6) & 1
    inv = where(rnd == 1, u32(0xFFFFFFFF), u32(0))
    w0 = _window(s - 32, r0, r1, r2, r3, r4, r5, r6) ^ inv
    w1 = _window(s - 64, r0, r1, r2, r3, r4, r5, r6) ^ inv
    w2 = _window(s - 96, r0, r1, r2, r3, r4, r5, r6) ^ inv
    w3 = _window(s - 128, r0, r1, r2, r3, r4, r5, r6) ^ inv
    first = w0 != 0
    lsh = where(first, _clz32(w0), _clz32(w1))
    lz = where(first, lsh, 32 + lsh)
    a = where(first, w0, w1)
    b = where(first, w1, w2)
    c = where(first, w2, w3)
    upper = where(lsh == 0, a, (a << lsh) | (b >> (32 - lsh)))
    nxt = where(lsh == 0, b, (b << lsh) | (c >> (32 - lsh)))
    hi24 = (upper >> 8).to(f32)
    lo24 = (((upper & 255) << 16) | (nxt >> 16)).to(f32)
    bpart = lo24 * 5.960464477539063e-08
    ph, pl = _two_prod(hi24, 1.5707963705062866)
    cross = hi24 * -4.371138828673793e-08 + bpart * 1.5707963705062866
    total = ph + (pl + cross)
    err = (pl + cross) - (total - ph)
    factor = f32(1.0) / _pow2(lz + 24)
    value_hi = total * factor
    value_lo = err * factor
    flip = rnd == 1
    return (n_int + rnd) & 3, where(flip, -value_hi, value_hi), where(flip, -value_lo, value_lo)


@kernel
def _sin_dd[F: fp](rh: F, rl: F) -> tuple[F, F]:
    """sin(rh + rl) as a double-float: the Cephes sinf polynomial on rh, with rl as its first-order correction."""
    zz = rh * rh
    poly = ((-1.9515295891e-4) * zz + 8.3321608736e-3) * zz - 1.6666654611e-1
    u = rh * zz * poly + rl
    hi = rh + u
    return hi, (rh - hi) + u


@kernel
def _cos_dd[F: fp](rh: F, rl: F) -> tuple[F, F]:
    """cos(rh + rl) as a double-float: the Cephes cosf polynomial, the rounding of 1 - zz/2 carried in the low word."""
    zz = rh * rh
    poly = ((2.443315711809948e-5) * zz - 1.388731625493765e-3) * zz + 4.166664568298827e-2
    half = 0.5 * zz
    s = 1.0 - half
    e = (1.0 - s) - half
    u = e + (zz * zz * poly - rh * rl)
    hi = s + u
    return hi, (s - hi) + u


@kernel
def _div_dd[F: fp](ah: F, al: F, bh: F, bl: F) -> F:
    """(ah + al) / (bh + bl): the leading quotient, corrected by the exact product error of that quotient."""
    q1 = ah / bh
    ph, pl = _two_prod(q1, bh)
    r = ((ah - ph) - pl) + (al - q1 * bl)
    return q1 + r / bh


@kernel
def _sin_composed[F: fp](x: F) -> F:
    """sin(x) for |x| > 2**13 (the guard's composed body): the quadrant selects sin or cos of the remainder."""
    ax = where(x < 0.0, -x, x)
    n, rh, rl = _reduce(ax)
    sh, _ = _sin_dd(rh, rl)
    ch, _ = _cos_dd(rh, rl)
    res = where(n == 0, sh, where(n == 1, ch, where(n == 2, -sh, -ch)))
    return where(x < 0.0, -res, res)


@kernel
def _cos_composed[F: fp](x: F) -> F:
    """cos(x) for |x| > 2**13 (the guard's composed body)."""
    ax = where(x < 0.0, -x, x)
    n, rh, rl = _reduce(ax)
    sh, _ = _sin_dd(rh, rl)
    ch, _ = _cos_dd(rh, rl)
    return where(n == 0, ch, where(n == 1, -sh, where(n == 2, -ch, sh)))


@kernel
def _tan_composed[F: fp](x: F) -> F:
    """tan(x) for |x| > 2**13 (the guard's composed body): sin over cos, or -cos over sin in the odd quadrants, as a
    double-float quotient."""
    ax = where(x < 0.0, -x, x)
    n, rh, rl = _reduce(ax)
    sh, sl = _sin_dd(rh, rl)
    ch, cl = _cos_dd(rh, rl)
    res = where((n & 1) == 0, _div_dd(sh, sl, ch, cl), -_div_dd(ch, cl, sh, sl))
    return where(x < 0.0, -res, res)


@Analytic
@_libm
@native(Apple, air={F16: "libm.sin"})
@operation
def sin[F: fp](x: F) -> F:
    """Sine; an infinite argument and a NaN argument give NaN.

    Measured on the CPU host (neon), exhaustive over the zero and normal f32 inputs with a normal result: 0.84581 ULP
    worst, at x = 1.5256375801806806e21 (bits 0x62a568f3). The CPU row is the host's libm sinf, so this figure is that
    libm's, as the device behavior the CPU runs.
    Measured on apple_m4, exhaustive over the zero and normal f32 inputs with a normal result: below 2**13 the
    precise row, whose results there stay at or under 3 ULP (none above 3 ULP lies below 16188.6; its worst over all
    |x| is 3.447 ULP, at x = 1.7807753674227712e16, bits 0x5a7d103b). From 2**13 up to the largest finite f32, over
    both signs, the composed body: 0.980 ULP worst, at x = 1.0379352470771026e21 (bits 0x626110fb).
    On apple_m4 a float32 call emits the subnormal-flush PrecisionWarning, as atan and sinpi do: the composed body's own
    arithmetic is the reason, and its inputs above 2**13 are never subnormal.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (sin needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.sin")


@Analytic
@_libm
@native(Apple, air={F16: "libm.cos"})
@operation
def cos[F: fp](x: F) -> F:
    """Cosine; an infinite argument and a NaN argument give NaN.

    Measured on apple_m4, exhaustive over both signs from 2**13 up to the largest finite f32: the composed body, 0.972
    ULP worst, at x = 2.3764891051994644e18 (bits 0x5e03ebf1). Below 2**13 the precise row, sampled at 2.54 ULP worst
    (no exhaustive figure yet). On apple_m4 a float32 call emits the subnormal-flush PrecisionWarning, as atan and sinpi
    do: the composed body's own arithmetic is the reason, and its inputs above 2**13 are never subnormal.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (cos needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.cos")


@Analytic
@_libm
@native(Apple, air={F16: "libm.tanh"})
@operation
def tanh[F: fp](x: F) -> F:
    """Hyperbolic tangent; an infinite argument gives 1 or -1, and a NaN argument gives NaN.

    Measured: not yet; no sampled ULP bound is recorded for tanh on any target.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (tanh needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.tanh")


@Analytic
@_libm
@native(Apple, air={F16: "libm.tan"})
@operation
def tan[F: fp](x: F) -> F:
    """Tangent of x in radians, correctly rounded where libm is; an infinite argument and a NaN argument give NaN.

    Measured on apple_m4, exhaustive over both signs from 2**13 up to the largest finite f32: the composed body, a
    double-float quotient of its sine and cosine, 1.328 ULP worst, at x = 1.5635106329974302e25 (bits 0x694eedcd).
    Below 2**13 the precise row, at most 4.91 ULP over the full range. On apple_m4 a float32 call emits the
    subnormal-flush PrecisionWarning, as atan and sinpi do: the composed body's own arithmetic is the reason, and its
    inputs above 2**13 are never subnormal.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (`libm.tan` accepts f32, f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.tan")


@specialize(
    sin,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.NATIVE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
@specialize(
    sin,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.REPEATABLE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
@specialize(
    sin,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.PORTABLE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
def _sin_apple[F: fp](x: F) -> F:
    return where((abs(x) > 8192.0) & (abs(x) <= 3.4028234663852886e38), _sin_composed(x), _native_row(x))


@specialize(
    cos,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.NATIVE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
@specialize(
    cos,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.REPEATABLE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
@specialize(
    cos,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.PORTABLE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
def _cos_apple[F: fp](x: F) -> F:
    return where((abs(x) > 8192.0) & (abs(x) <= 3.4028234663852886e38), _cos_composed(x), _native_row(x))


@specialize(
    tan,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.NATIVE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
@specialize(
    tan,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.REPEATABLE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
@specialize(
    tan,
    Apple,
    operands=frozenset({F32}),
    reproducibility=frozenset({Reproducibility.PORTABLE}),
    kinds=frozenset({Container.SCALAR, Container.TENSOR}),
)
def _tan_apple[F: fp](x: F) -> F:
    return where((abs(x) > 8192.0) & (abs(x) <= 3.4028234663852886e38), _tan_composed(x), _native_row(x))


@Analytic
@_libm
@native(Apple, air={F16: "libm.asin"})
@operation
def asin[F: fp](x: F) -> F:
    """Inverse sine of x in radians, for x in [-1, 1]; an argument outside it gives NaN, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 2 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: sin, the inverse of asin on [-pi/2, pi/2].

    """
    intercepted_by_capture("math.asin")


@Analytic
@_libm
@native(Apple, air={F16: "libm.acos"})
@operation
def acos[F: fp](x: F) -> F:
    """Inverse cosine of x in radians, in [0, pi], for x in [-1, 1]; an argument outside it gives NaN, and a NaN
    argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 2 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: cos, the inverse of acos on [0, pi].

    """
    intercepted_by_capture("math.acos")


@Analytic
@_libm
@native(Apple, air={F16: "libm.atan"})
@operation
def atan[F: fp](x: F) -> F:
    """Inverse tangent of x in radians, in (-pi/2, pi/2); an infinite argument gives plus or minus pi/2, and a NaN
    argument gives NaN.

    Accuracy, vendor figures: Apple 5 ulp (Metal Shading Language, table 8.1); NVIDIA 2 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: atan2, which takes the quadrant from both of its arguments.

    """
    intercepted_by_capture("math.atan")


@Analytic
@_libm
@native(Apple, air={F16: "libm.sinh"})
@operation
def sinh[F: fp](x: F) -> F:
    """Hyperbolic sine of x; an infinite argument gives infinity with its sign, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 3 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: asinh, the inverse of sinh.

    """
    intercepted_by_capture("math.sinh")


@Analytic
@_libm
@native(Apple, air={F16: "libm.cosh"})
@operation
def cosh[F: fp](x: F) -> F:
    """Hyperbolic cosine of x; an infinite argument gives +infinity, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 2 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: acosh, the inverse of cosh on [1, inf).

    """
    intercepted_by_capture("math.cosh")


@Analytic
@_libm
@operation
def asinh[F: fp](x: F) -> F:
    """Inverse hyperbolic sine of x; an infinite argument gives infinity with its sign, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 3 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: sinh, the inverse of asinh.

    """
    intercepted_by_capture("math.asinh")


@Analytic
@_libm
@operation
def acosh[F: fp](x: F) -> F:
    """Inverse hyperbolic cosine of x for x in [1, inf); an argument below 1 gives NaN, an infinite argument gives
    infinity, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 4 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: cosh, the inverse of acosh on [0, inf).

    """
    intercepted_by_capture("math.acosh")


@Analytic
@_libm
@operation
def atanh[F: fp](x: F) -> F:
    """Inverse hyperbolic tangent of x for x in (-1, 1); x equal to plus or minus 1 gives plus or minus infinity, an
    argument outside [-1, 1] gives NaN, and a NaN argument gives NaN.

    Accuracy, vendor figures: Apple 5 ulp (Metal Shading Language, table 8.1); NVIDIA 3 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: tanh, the inverse of atanh.

    """
    intercepted_by_capture("math.atanh")


arccos = acos  # NumPy and torch spell the inverse trigonometric functions with arc; the same objects
arccosh = acosh
arcsin = asin
arcsinh = asinh
arctan = atan
arctanh = atanh


@Analytic
@_libm
@operation
def sinpi[F: fp](x: F) -> F:
    """Sine of pi * x, with x in units of pi; an infinite argument and a NaN argument give NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 1 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: sin, which takes its argument in radians.

    """
    intercepted_by_capture("math.sinpi")


@Analytic
@_libm
@operation
def cospi[F: fp](x: F) -> F:
    """Cosine of pi * x, with x in units of pi; an infinite argument and a NaN argument give NaN.

    Accuracy, vendor figures: Apple 4 ulp (Metal Shading Language, table 8.1); NVIDIA 1 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: cos, which takes its argument in radians.

    """
    intercepted_by_capture("math.cospi")


@Analytic
@_libm
@operation
def tanpi[F: fp](x: F) -> F:
    """Tangent of pi * x, with x in units of pi; an infinite argument and a NaN argument give NaN. At a half integer,
    where the tangent has a pole, the value is the device's own and is not measured.

    Accuracy, vendor figures: Apple 6 ulp (Metal Shading Language, table 8.1); NVIDIA: the composite
    sinpi(x) / cospi(x), since libdevice has no tanpi, so no vendor figure. Measured: no sampled ULP bound yet.
    Related: tan, which takes its argument in radians.

    """
    intercepted_by_capture("math.tanpi")


@specialize(tanpi, NV, CPU, operands=frozenset({F32, F64}))
def _tanpi_nv[F: fp](x: F) -> F:
    return sinpi(x) / cospi(x)


@specialize(sinpi, CPU, operands=frozenset({F32, F64}))
def _sinpi_cpu[F: fp](x: F) -> F:
    """sin(pi x) from x reduced by halves, which is exact: x = n / 2 + r with n whole and |r| at most 1/4. The rounded
    pi then multiplies r alone, so a whole x gives a zero with the sign of x, and a large x loses nothing."""
    even = abs(x) >= 9007199254740992.0  # from 2**53 on every float is an even whole number, and x + x may overflow
    held = where(even, x * 0.0, x)  # zero for a finite x, a NaN for an infinite one
    n = rint(held + held)
    rest = held - n * 0.5
    q = n - 4.0 * floor(n * 0.25)
    s = sin(rest * 3.141592653589793)
    c = cos(rest * 3.141592653589793)
    value = where(q == 0.0, s, where(q == 1.0, c, where(q == 2.0, -s, -c)))
    return where(value == 0.0, copysign(0.0, x), value)


@specialize(cospi, CPU, operands=frozenset({F32, F64}))
def _cospi_cpu[F: fp](x: F) -> F:
    """cos(pi x) from x reduced by halves, as `_sinpi_cpu` reduces it: a half integer gives +0."""
    even = abs(x) >= 9007199254740992.0  # from 2**53 on every float is an even whole number, and x + x may overflow
    held = where(even, x * 0.0, x)  # zero for a finite x, a NaN for an infinite one
    n = rint(held + held)
    rest = held - n * 0.5
    q = n - 4.0 * floor(n * 0.25)
    s = sin(rest * 3.141592653589793)
    c = cos(rest * 3.141592653589793)
    value = where(q == 0.0, c, where(q == 1.0, -s, where(q == 2.0, -c, s)))
    return where(value == 0.0, 0.0, value)


@Analytic
@_libm
@native(Apple, air={F16: "libm.exp10"})
@operation
def exp10[F: fp](x: F) -> F:
    """IEEE base-ten exponential; overflow returns infinity, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (exp10 needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return exp2(x * 3.321928094887362)


@Power
@_libm
@native(Apple, air={(F16, F16): "libm.pow"})
@operation
def pow[F: fp](
    x: F | Tile[F] | Tensor[F],
    y: F | float | Tile[F] | Tensor[F],
) -> F | Tile[F] | Tensor[F]:
    """Power x to the y through libm; a zero base to a negative power gives infinity, minus infinity for minus zero to
    an odd integer, and a negative base to a non-integer power gives NaN.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (pow needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.pow")


# The precise composites of the functions Metal has no precise form of. NVIDIA keeps libdevice's printed rows; Apple
# takes the bodies below, which are plain krn code over exp, log, sqrt, fma and copysign. The rows name f32, since the
# AIR dialect refuses float64 before any row (DIALECT_REFUSED). A subnormal operand reads as zero on Apple, since the
# device flushes float32 subnormals.


@Unary
@_libm
@operation
def cbrt[F: fp](x: F) -> F:
    """The cube root; zero, infinity and NaN return themselves, with their sign.

    Apple: Newton's step for y**3 = |x| from the seed exp(log(|x|) / 3), with the sign of x copied on. Measured on
    apple_m4 on 4,161,410 random float32 bit patterns with normal inputs: at most 1 ulp of the correctly rounded result;
    a subnormal input gives a zero with its sign.
    """
    intercepted_by_capture("math.cbrt")


@specialize(cbrt, Apple, operands=frozenset({F32}))
def _cbrt_apple[F: fp](x: F) -> F:
    a = copysign(x, 1.0)  # |x| that keeps the operand's type
    y = exp(log(a) / 3.0)
    y = y + (a / (y * y) - y) / 3.0
    # a finite a that is not positive is zero (a subnormal is flushed by the multiply, not by copysign), with x's sign
    return copysign(y, x) if a > 0.0 and isfinite(a) else copysign(a * 0.0, x) if isfinite(a) else copysign(a, x)


@Analytic
@_libm
@operation
def expm1[F: fp](x: F) -> F:
    """e**x - 1, accurate near zero: -1 for an argument of -inf, and infinity when e**x overflows.

    Apple, scalar and Vector or Tensor forms: fdlibm's expm1f (FreeBSD s_expm1f.c, float only). Measured on apple_m4,
    exhaustive over every finite float32 input with a normal result: 0.813 ulp worst, at x = 0.3628464639186859 (bits
    0x3eb9c703). An argument below -40 gives -1, and one at or above 88.72283935546875 gives infinity.
    Apple, tile forms: Kahan's correction, (e**x - 1) / log(e**x) * x, measured at 4.56 ulp on normal inputs; the tile
    printer does not yet lower the nested kernel calls and locals of the fdlibm form, so tiles keep this body.
    A subnormal input returns itself.
    """
    intercepted_by_capture("math.expm1")


@kernel
def _two_to(k):
    """2**k for an integer tile -127 <= k <= 127: 1 / 2**a for a negative k, exact while the power stays normal."""
    p = _pow2(where(k < 0, -k, k).to(u32))
    return where(k < 0, f32(1.0) / p, p)


@specialize(expm1, Apple, operands=frozenset({F32}), kinds=frozenset({Container.SCALAR, Container.TENSOR}))
def _expm1_apple_fdlibm[F: fp](x: F) -> F:
    z = where(isfinite(x), where(x < -40.0, -40.0, where(x >= 88.72283935546875, 88.0, x)), 0.0)
    ax = abs(z)
    mid = ax > 0.3465735912322998
    near = ax < 1.0397207736968994
    pos_band = mid & near & (z >= 0.0)
    neg_band = mid & near & (z < 0.0)
    kw = (1.4426950216e00 * z + where(z < 0.0, -0.5, 0.5)).to(i32)
    tw = kw.to(f32)
    k = where(pos_band, 1, where(neg_band, -1, where(mid, kw, 0)))
    hi = where(
        pos_band,
        z - 6.9313812256e-01,
        where(neg_band, z + 6.9313812256e-01, where(mid, z - tw * 6.9313812256e-01, z)),
    )
    lo = where(pos_band, 9.0580006145e-06, where(neg_band, -9.0580006145e-06, where(mid, tw * 9.0580006145e-06, 0.0)))
    xr = where(mid, hi - lo, z)
    c = where(mid, (hi - xr) - lo, 0.0)
    hfx = 0.5 * xr
    hxs = xr * hfx
    r1 = 1.0 + hxs * (-3.3333212137e-2 + hxs * 1.5807170421e-3)
    t = 3.0 - r1 * hfx
    e = hxs * ((r1 - t) / (6.0 - xr * t))
    out_k0 = xr - (xr * e - hxs)
    e1 = (xr * (e - c) - c) - hxs
    out_m1 = 0.5 * (xr - e1) - 0.5
    out_p1 = where(xr < -0.25, -2.0 * (e1 - (xr + 0.5)), 1.0 + 2.0 * (xr - e1))
    kc = where(k < -126, -126, where(k > 127, 127, k))
    twopk = _two_to(kc)
    y_big = (1.0 - (e1 - xr)) * twopk * where(k == 128, 2.0, 1.0) - 1.0
    kcs = where(k < 0, 0, where(k > 31, 31, k))
    t_small = 1.0 - _two_to(-kcs)
    y_small = (t_small - (e1 - xr)) * twopk
    kch = where(k < 0, 0, where(k > 127, 127, k))
    t_hi = _two_to(-kch)
    y_hi = ((xr - (e1 + t_hi)) + 1.0) * twopk
    core = where(k == -1, out_m1, out_k0)
    core = where(k == 1, out_p1, core)
    core = where((k <= -2) | (k > 56), y_big, core)
    core = where((k >= 2) & (k < 23), y_small, core)
    core = where((k >= 23) & (k <= 56), y_hi, core)
    out = where(isfinite(x), core, x + x)
    out = where(out > 3.4028234663852886e38, 3.4028234663852886e38, out)
    out = where(abs(x) < 2.98023223876953125e-08, x, out)
    out = where(x >= 88.72283935546875, (core + 3.4028234663852886e38) * 2.0, out)
    return where(x < -40.0, -1.0, out)


@specialize(expm1, Apple, operands=frozenset({F32}), kinds=frozenset({Container.TILE}))
def _expm1_apple[F: fp](x: F) -> F:
    u = exp(x)
    value = u - 1.0 if x >= 1.0 or u == 0.0 else (u - 1.0) / log(u) * x
    return x if u == 1.0 else value if isfinite(u) else u


@Analytic
@_libm
@operation
def log1p[F: fp](x: F) -> F:
    """log(1 + x), accurate near zero: -infinity at -1, NaN below -1, and infinity at infinity.

    Apple: fdlibm's log1pf, the reduction of 1 + x to [sqrt(2)/2, sqrt(2)) and the series of 2 atanh, in float32:
    0.55 ulp over a sixteenth of the float32 inputs. A tile keeps Kahan's correction, log(u) / (u - 1) * x with
    u = 1 + x (3.92 ulp on normal inputs), until the bits of a tile can be read.
    """
    intercepted_by_capture("math.log1p")


@kernel
def _erf_near[F: fp](ax: F) -> F:
    """fdlibm's R / S on [0, 0.84375), so that erf(ax) = ax + ax * R / S with z = ax * ax."""
    z = ax * ax
    numerator = polyval(
        z,
        (
            1.28379167095512558561e-01,
            -3.25042107247001499370e-01,
            -2.84817495755985104766e-02,
            -5.77027029648944159157e-03,
            -2.37630166566501626084e-05,
        ),
    )
    denominator = polyval(
        z,
        (
            1.0,
            3.97917223959155352819e-01,
            6.50222499887672944485e-02,
            5.08130628187576562776e-03,
            1.32494738004321644526e-04,
            -3.96022827877536812320e-06,
        ),
    )
    return numerator / denominator


@kernel
def _erf_middle[F: fp](ax: F) -> F:
    """fdlibm's P / Q on [0.84375, 1.25), so that erf(ax) = erx + P / Q with s = ax - 1."""
    s = ax - 1.0
    numerator = polyval(
        s,
        (
            -2.36211856075265944077e-03,
            4.14856118683748331666e-01,
            -3.72207876035701323847e-01,
            3.18346619901161753674e-01,
            -1.10894694282396677476e-01,
            3.54783043256182359371e-02,
            -2.16637559486879084300e-03,
        ),
    )
    denominator = polyval(
        s,
        (
            1.0,
            1.06420880400844228286e-01,
            5.40397917702171048937e-01,
            7.18286544141962662868e-02,
            1.26171219808761642112e-01,
            1.36370839120290507362e-02,
            1.19844998467991074170e-02,
        ),
    )
    return numerator / denominator


@kernel
def _two_sum(a, b):
    """The rounded sum of a and b and its exact error."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@kernel
def _dd_add(ah, al, bh, bl):
    """The double-float sum of (ah, al) and (bh, bl)."""
    s, e = _two_sum(ah, bh)
    e = e + (al + bl)
    hi = s + e
    return hi, e - (hi - s)


@kernel
def _dd_mul(ah, al, bh, bl):
    """The double-float product of (ah, al) and (bh, bl)."""
    p, e = _two_prod(ah, bh)
    return p, e + (ah * bl + al * bh)


@kernel
def _dd_step(ph, pl, rh, rl, c):
    """p * r + c in double-float, for a double-float p and r and a float c."""
    mh, ml = _dd_mul(ph, pl, rh, rl)
    return _dd_add(mh, ml, c, mh * 0.0)


@kernel
def _exp_dd_raw(xh, xl):
    """exp(xh + xl) = (hi + lo) * 2**k as a double-float (hi, lo) of order one, and the integer k, for an argument
    clipped below at -100: the exponent k = round(x / ln 2), the remainder in double-float, and its degree-8 Taylor
    polynomial in double-float. The scale 2**k is left to the caller, so no intermediate is subnormal on Apple."""
    xh = where(xh < -100.0, -100.0, xh)
    k = where(xh < 0.0, xh * 1.4426950408889634 - 0.5, xh * 1.4426950408889634 + 0.5).to(i32)
    kf = k.to(f32)
    rh, e1 = _two_sum(xh, -(kf * 6.93145751953125e-01))
    r_h, r_l = _two_sum(rh, (e1 + xl) - kf * 1.4286068203094172e-06)
    ph = r_h * 0.0 + 2.48015873e-05
    pl = r_h * 0.0
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 1.984126984e-04)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 1.388888889e-03)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 8.333333333e-03)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 4.166666667e-02)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 1.666666667e-01)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 5.0e-01)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 1.0)
    ph, pl = _dd_step(ph, pl, r_h, r_l, r_h * 0.0 + 1.0)
    return ph, pl, k


@kernel
def _erfc_tail_dd(ax):
    """fdlibm's erfc on [1.25, inf) with its two exponentials combined into one double-float exp, of the argument
    -z * z - 9/16 + (z - t) * (z + t) + R / S, then divided by t: the only rounding left is the final one."""
    t = where(ax < 1.25, 1.25, where(ax < 28.0, ax, 28.0))
    s = 1.0 / (t * t)
    numerator = polyval(
        s,
        (
            -9.86494403484714822705e-03,
            -6.93858572707181764372e-01,
            -1.05586262253232909814e01,
            -6.23753324503260060396e01,
            -1.62396669462573470355e02,
            -1.84605092906711035994e02,
            -8.12874355063065934246e01,
            -9.81432934416914548592e00,
        ),
    )
    denominator = polyval(
        s,
        (
            1.0,
            1.96512716674392571292e01,
            1.37657754143519042600e02,
            4.34565877475229228821e02,
            6.45387271733267880336e02,
            4.29008140027567833386e02,
            1.08635005541779435134e02,
            6.57024977031928170135e00,
            -6.04244152148580987438e-02,
        ),
    )
    numerator_far = polyval(
        s,
        (
            -9.86494292470009928597e-03,
            -7.99283237680523006574e-01,
            -1.77579549177547519889e01,
            -1.60636384855821916062e02,
            -6.37566443368389627722e02,
            -1.02509074650356538176e03,
            -4.83519191608651397019e02,
        ),
    )
    denominator_far = polyval(
        s,
        (
            1.0,
            3.03380607434824582924e01,
            3.25792512996573918826e02,
            1.53672958608443695994e03,
            3.19985821950859553908e03,
            2.55305040643316442583e03,
            4.74528541206955367215e02,
            -2.24409524465858183362e01,
        ),
    )
    num = where(t < 2.857142857142857, numerator, numerator_far)
    den = where(t < 2.857142857142857, denominator, denominator_far)
    qh = num / den
    ph, pe = _two_prod(qh, den)
    qlo = ((num - ph) - pe) / den
    c = t * 4097.0
    z = c - (c - t)
    ah, al = _two_sum(-(z * z), -0.5625)
    sh, se = _two_sum(z, t)
    bh, bl = _dd_mul(z - t, z * 0.0, sh, se)
    bh, bl = _dd_add(bh, bl, qh, qlo)
    p1h, p1l, k1 = _exp_dd_raw(ah, al)
    p2h, p2l, k2 = _exp_dd_raw(bh, bl)
    pdh, pdl = _dd_mul(p1h, p1l, p2h, p2l)
    denominator = (pdh + pdl) / t
    kk = k1 + k2
    half = (kk.to(f32) * 0.5).to(i32)
    return denominator * _two_to(half) * _two_to(kk - half)


@kernel
def _erfc_tail[F: fp](ax: F) -> F:
    """fdlibm's erfc on [1.25, inf): exp(-z * z - 9/16) * exp((z - ax) * (z + ax) + R / S) / ax, with z the 12-bit high
    part of ax, so that z * z is exact. The exponent is split so that its rounding stays small. Past 28 the value
    underflows, so ax is clamped."""
    t = ax if ax < 28.0 else recip(ax) * 0.0 + 28.0  # 28 for every larger ax, infinity included
    s = 1.0 / (t * t)
    numerator = polyval(
        s,
        (
            -9.86494403484714822705e-03,
            -6.93858572707181764372e-01,
            -1.05586262253232909814e01,
            -6.23753324503260060396e01,
            -1.62396669462573470355e02,
            -1.84605092906711035994e02,
            -8.12874355063065934246e01,
            -9.81432934416914548592e00,
        ),
    )
    denominator = polyval(
        s,
        (
            1.0,
            1.96512716674392571292e01,
            1.37657754143519042600e02,
            4.34565877475229228821e02,
            6.45387271733267880336e02,
            4.29008140027567833386e02,
            1.08635005541779435134e02,
            6.57024977031928170135e00,
            -6.04244152148580987438e-02,
        ),
    )
    numerator_far = polyval(
        s,
        (
            -9.86494292470009928597e-03,
            -7.99283237680523006574e-01,
            -1.77579549177547519889e01,
            -1.60636384855821916062e02,
            -6.37566443368389627722e02,
            -1.02509074650356538176e03,
            -4.83519191608651397019e02,
        ),
    )
    denominator_far = polyval(
        s,
        (
            1.0,
            3.03380607434824582924e01,
            3.25792512996573918826e02,
            1.53672958608443695994e03,
            3.19985821950859553908e03,
            2.55305040643316442583e03,
            4.74528541206955367215e02,
            -2.24409524465858183362e01,
        ),
    )
    ratio = numerator / denominator if t < 2.857142857142857 else numerator_far / denominator_far
    c = t * 4097.0
    z = c - (c - t)
    return exp(z * z * -1.0) * 0.569782824730923 * exp((z - t) * (z + t) + ratio) / t


@Unary
@_libm
@operation
def erf[F: fp](x: F) -> F:
    """The error function, 2 / sqrt(pi) times the integral of e**-t**2 from 0 to x; erf(NaN) is NaN.

    Apple: fdlibm's s_erf.c, its rational approximations on [0, 0.84375), [0.84375, 1.25) and [1.25, inf), each odd in
    x. Measured on apple_m4 over every float32 input: 1.68 ulp on normal inputs; a subnormal input reads as zero.
    """
    intercepted_by_capture("math.erf")


@specialize(erf, Apple, operands=frozenset({F32}))
def _erf_apple[F: fp](x: F) -> F:
    ax = copysign(x, 1.0)
    small = ax * (1.0 + _erf_near(ax))
    middle = _erf_middle(ax) + 8.45062911510467529297e-01
    tail = (_erfc_tail(ax) - 1.0) * -1.0
    magnitude = small if ax < 0.84375 else middle if ax < 1.25 else tail
    return x if x != x else copysign(magnitude, x)


@_libm
@operation
def erfc[F: fp](x: F) -> F:
    """The complementary error function, 1 - erf(x); erfc(-inf) is 2 and erfc(inf) is 0, and erfc(NaN) is NaN.

    Apple, scalar and Vector or Tensor forms: fdlibm's s_erf.c, the same approximations as erf, with
    erfc(-x) = 2 - erfc(x), and the exponential tail in double-float (one exp of the combined argument, the division
    by x in double-float).
    Measured on apple_m4 by sampling 4,194,304 uniform float32 in [-6, 6] against float64: 2.49 ulp worst, at x = 0.814
    (the near branch, which is the erf approximation); over 1,244,694 uniform float32 in [1.25, 28): 1.95 ulp worst, at
    x = 1.322. Apple, tile forms: the same approximations with the tail's two exponentials taken from the device's exp,
    5.41 ulp worst near x = 1.32, since the tile printer does not yet lower the nested calls of the double-float tail.
    Results below 2**-126 read as zero.
    """
    intercepted_by_capture("math.erfc")


@specialize(erfc, Apple, operands=frozenset({F32}), kinds=frozenset({Container.TILE}))
def _erfc_apple[F: fp](x: F) -> F:
    ax = copysign(x, 1.0)
    small = _erf_near(ax)
    near = (ax * (1.0 + small) - 1.0) * -1.0 if ax < 0.25 else (ax * small + (ax - 0.5) - 0.5) * -1.0
    middle = (_erf_middle(ax) - 1.54937088489532470703e-01) * -1.0
    tail = _erfc_tail(ax)
    value = near if ax < 0.84375 else middle if ax < 1.25 else tail
    return x if x != x else value if x >= 0.0 else (value - 2.0) * -1.0


@specialize(erfc, Apple, operands=frozenset({F32}), kinds=frozenset({Container.SCALAR, Container.TENSOR}))
def _erfc_apple_dd[F: fp](x: F) -> F:
    ax = copysign(x, 1.0)
    small = _erf_near(ax)
    near = (ax * (1.0 + small) - 1.0) * -1.0 if ax < 0.25 else (ax * small + (ax - 0.5) - 0.5) * -1.0
    middle = (_erf_middle(ax) - 1.54937088489532470703e-01) * -1.0
    tail = _erfc_tail_dd(ax)
    value = near if ax < 0.84375 else middle if ax < 1.25 else tail
    return x if x != x else value if x >= 0.0 else (value - 2.0) * -1.0


@Binary
@_libm
@operation
def hypot[F: fp](x: F, y: F) -> F:
    """The Euclidean length sqrt(x * x + y * y), without overflow or underflow of the squares; infinity wins over NaN.

    Apple: the scaled form big * sqrt(1 + (small / big)**2), with the square formed by one fused multiply-add, as Moler
    and Morrison's Pythagorean sum (1983). Measured on apple_m4 on 2e7 random pairs: 1.98 ulp on normal results.
    """
    intercepted_by_capture("math.hypot")


@specialize(hypot, Apple, operands=frozenset({F32}))
def _hypot_apple[F: fp](x: F, y: F) -> F:
    a = copysign(x, 1.0)
    b = copysign(y, 1.0)
    big = a if a >= b else b
    small = b if a >= b else a
    scaled = small / big if big > 0.0 else small
    magnitude = big * sqrt(fma(scaled, scaled, 1.0))
    return a if (a == a and not isfinite(a)) else b if (b == b and not isfinite(b)) else magnitude


@Rounded
@_elementwise
@compose(_recip, NV, Apple, operands=FLOAT32_64)
@operation
def recip[F: fp](x: F) -> F:
    """IEEE 1 / x, correctly rounded; 1 / 0 returns infinity, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (reciprocal needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return 1.0 / x


@Analytic
@_elementwise
@compose(_rsqrt, NV, Apple, operands=FLOAT32_64)
@operation
def rsqrt[F: fp](x: F) -> F:
    """1 / sqrt(x) in the operand's own type. The quotient of one by the root rounds twice, up to 1.49 ULP, so it is
    corrected by one Newton step on its exact residual 1 - x r**2, which 2 fused products hold in 2 floats: the
    result is then within 0.5 ULP in float32 over the 4,159,504 points of the sweep of the tests, on neon and on
    avx2. The NVIDIA and Apple rows are their own forms and do not use this body.

    A negative x returns NaN, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (rsqrt needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    estimate = 1.0 / sqrt(x)
    high = x * estimate
    low = fma(x, estimate, -high)
    residual = fma(-high, estimate, 1.0) - low * estimate
    refined = fma(0.5 * estimate, residual, estimate)
    # a zero, an infinity and a NaN estimate are the answer already, and their residual is no number
    return where((estimate - estimate == 0.0) and (estimate != 0.0), refined, estimate)


@RoundedQuotient
@_elementwise
@compose(_div, NV, Apple, operands=FLOAT32_64)
@operation
def div[F: fp](x: F, y: F | float) -> F:
    """IEEE division x / y, correctly rounded; a zero divisor returns infinity or NaN, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (div needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return x / y


@Unary
@_elementwise
@native(Apple, air={F16: "libm.floor"})
@compose(_floor, NV, Apple, CPU, operands=FLOAT32_64)
@operation
def floor[F: fp](x: F) -> F:
    """Round toward negative infinity, returning the float type, never an int or an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (floor needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.floor")


@Unary
@_elementwise
@native(Apple, air={F16: "libm.ceil"})
@compose(_ceil, NV, Apple, CPU, operands=FLOAT32_64)
@operation
def ceil[F: fp](x: F) -> F:
    """Round toward positive infinity, returning the float type, never an int or an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (ceil needs f32 or f64, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.ceil")


@Binary
@_libm
@native(Apple, air={(F16, F16): "libm.copysign"})
@operation
def copysign[F: fp](x: F, y: F) -> F:
    """Magnitude of x with the sign of y, including signed zero; a NaN operand passes through.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (copysign needs matching f32 or f64 scalars, got bf16 and bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    intercepted_by_capture("math.copysign")


@overload
def atan2[F: fp](y: F, x: F | float) -> F: ...


@overload
def atan2[F: fp, D: Rank, U: Rank](y: Tile[F, D], x: Tile[F, U] | F | float) -> Tile[F]: ...


@overload
def atan2[F: fp, D: Rank, U: Rank](y: Tensor[F, D], x: Tensor[F, U] | F | float) -> Tensor[F]: ...


@overload
def atan2[F: fp](y: float, x: F) -> F: ...


@overload
def atan2[F: fp, D: Rank](y: float, x: Tile[F, D]) -> Tile[F, D]: ...


@overload
def atan2[F: fp, D: Rank](y: float, x: Tensor[F, D]) -> Tensor[F, D]: ...


@_libm
@operation
def atan2[F: fp](
    y: F | float | Tile[F] | Tensor[F],
    x: F | float | Tile[F] | Tensor[F],
) -> F | Tile[F] | Tensor[F]:
    """Angle in radians of the point (x, y), in [-pi, pi]; the signs of y and x pick the quadrant, and a NaN argument
    gives NaN. A signed zero picks the branch, and an infinite argument gives the angle of the limit.

    Accuracy, vendor figures: Apple 6 ulp (Metal Shading Language, table 8.1); NVIDIA 3 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: atan, which takes one ratio and so cannot tell opposite quadrants apart.

    """
    intercepted_by_capture("math.atan2")


@Binary
@_libm
@operation
def fmod[F: fp](x: F, y: F) -> F:
    """Remainder of x divided by y, with the sign of x, as C's fmod gives it; a zero y or an infinite x gives NaN, and a
    NaN argument gives NaN.

    Accuracy, vendor figures: Apple 0 ulp (Metal Shading Language, table 8.1); NVIDIA: see the CUDA math API, which
    states no ulp figure. Measured: no sampled ULP bound yet.
    Related: `%`, which floors the quotient, so the two differ in sign when x is negative.

    """
    intercepted_by_capture("math.fmod")


@Binary
@_libm
@operation
def nextafter[F: fp](x: F, y: F) -> F:
    """The next representable float after x toward y, and y when x equals y; a NaN argument gives NaN, and an infinite x
    steps inward to the largest finite value.

    Accuracy, vendor figures: Apple 0 ulp (Metal Shading Language, table 8.1); NVIDIA: see the CUDA math API, which
    states no ulp figure. Measured: no sampled ULP bound yet.

    """
    intercepted_by_capture("math.nextafter")


@Predicate
@_elementwise
@compose(_isnan, NV, Apple, operands=FLOAT32_64)
@operation
def isnan[F: fp](x: F) -> u1:
    """Test IEEE NaN without an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (math predicate or intrinsic needs an f32 or f64 scalar, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return u1(x != x)


@Predicate
@_elementwise
@compose(_isfinite, NV, Apple, operands=FLOAT32_64)
@operation
def isfinite[F: fp](x: F) -> u1:
    """Test IEEE finiteness without an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (math predicate or intrinsic needs an f32 or f64 scalar, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    """
    return u1((x - x) == 0)


@_elementwise
@compose(_ldexp, NV, Apple, operands=frozenset({F32, F64, I32}))
@operation
def ldexp[F: fp](x: F, exponent: i32) -> F:
    """IEEE scaling by a power of two; overflow returns infinity, never an exception.

    Supported on (generated):
        NVIDIA: sm_80+ native (bf16 refused; f16 refused)
        Apple: apple_m1+ refused (math predicate or intrinsic needs an f32 or f64 scalar, got bf16) (f32 native)
        AMD: gfx942+ native (bf16 refused; f16 refused)
        CPU: avx2+ native (bf16 refused; f16 refused)
    Requires: NVIDIA from sm_80: CUDA 11.0, driver 450.80.02, PTX ISA 7.0; Apple from apple_m1: Apple7; AMD from
        gfx942: gfx942; CPU from avx2: AVX2.

    Where no native row exists (the CPU), the body scales by exact powers of two: steps of 2**64 while the exponent is
    large, then 2**32 down to 2**1, so the result is exact in the normal range, and a subnormal result is rounded at
    each step.
    """
    scaled = x
    rest = where(exponent > 2200, 2200, where(exponent < -2200, -2200, exponent))
    for _ in range(35):
        up = rest >= 64
        down = rest <= -64
        scaled = where(up, scaled * 1.8446744073709552e19, where(down, scaled * 5.421010862427522e-20, scaled))
        rest = where(up, rest - 64, where(down, rest + 64, rest))
    up = rest >= 32
    down = rest <= -32
    scaled = where(up, scaled * 4294967296.0, where(down, scaled * 2.3283064365386963e-10, scaled))
    rest = where(up, rest - 32, where(down, rest + 32, rest))
    up = rest >= 16
    down = rest <= -16
    scaled = where(up, scaled * 65536.0, where(down, scaled * 1.52587890625e-05, scaled))
    rest = where(up, rest - 16, where(down, rest + 16, rest))
    up = rest >= 8
    down = rest <= -8
    scaled = where(up, scaled * 256.0, where(down, scaled * 0.00390625, scaled))
    rest = where(up, rest - 8, where(down, rest + 8, rest))
    up = rest >= 4
    down = rest <= -4
    scaled = where(up, scaled * 16.0, where(down, scaled * 0.0625, scaled))
    rest = where(up, rest - 4, where(down, rest + 4, rest))
    up = rest >= 2
    down = rest <= -2
    scaled = where(up, scaled * 4.0, where(down, scaled * 0.25, scaled))
    rest = where(up, rest - 2, where(down, rest + 2, rest))
    up = rest >= 1
    down = rest <= -1
    scaled = where(up, scaled * 2.0, where(down, scaled * 0.5, scaled))
    return scaled


@Unary
@_elementwise
@native(Apple, air={F16: "libm.trunc"})
@compose(_trunc, NV, Apple, CPU, operands=FLOAT32_64)
@operation
def trunc[F: fp](x: F) -> F:
    """Round toward zero."""
    intercepted_by_capture("math.trunc")


@Fused
@missing(
    instead="fma takes f32 or f64, and a half type where the target has a fused instruction for it: convert the "
    "operands with .to(T.f32)"
)
@compose(_fma_half, NV, Apple, operands=frozenset({F16}))
@compose(_fma_half, NV, minimum=at_least(NV, "sm_80"), operands=frozenset({BF16}))
@compose(_fma, NV, Apple, CPU, operands=FLOAT32_64)
@operation
def fma[T: Scalar](
    a: T | Tile[T] | Tensor[T],
    b: T | float | Tile[T] | Tensor[T],
    c: T | float | Tile[T] | Tensor[T],
) -> T | Tile[T] | Tensor[T]:
    """`a * b + c` with one rounding, in the type of the operands (`fma.rn.f32`, `v_fma_f32`, `fma`)."""
    intercepted_by_capture("math.fma")


@Modulus
@native(Apple, air={F16: "libm.abs"})
@compose(_absolute_float, Target, operands=FLOATS | {PY_FLOAT})
@compose(_absolute_signed, Target, operands=SIGNED)
@compose(_identity, Target, operands=UNSIGNED)
@operation
def abs[X: ℝ](
    x: X | Tile[X] | Tensor[X] | float | int,
) -> X | Tile[X] | Tensor[X] | float | int:
    """Absolute value: a float clears its sign bit, and a signed integer negates when it is negative, so the minimum
    of its type raises. Python's `abs` is this operation."""
    return where(x < 0, -x, x)


same_as(builtins.abs, abs)


@overload
def checked_abs[X: Integer](x: X) -> X: ...
@overload
def checked_abs[X: Integer, D: Rank](x: Tile[X, D]) -> Tile[X, D]: ...
@compose(_exact_absolute, Target, operands=SIGNED)
@compose(_identity, Target, operands=UNSIGNED)
@operation
def checked_abs[X: Integer](x: X | Tile[X]) -> X | Tile[X]:
    """Absolute value of an integer, raising OverflowError for the minimum of a signed type, whose magnitude does not
    fit its type. The explicit form of `abs`, which wraps. Elementwise on tiles."""
    intercepted_by_capture("math.checked_abs")


@Wholed
@native(Apple, air={F16: "libm.rint"})
@compose(_round_float, Target, operands=FLOATS | {PY_FLOAT})
@operation
def round[X: Scalar](
    x: X | Tile[X] | Tensor[X],
) -> X | Tile[X] | Tensor[X]:
    """Round half to even, as Python's `round` does, keeping a float's type; an integer is already whole.

    With a mode, `round(x, T.rd)` is `floor`, `T.ru` is `ceil`, `T.rz` is `trunc`, and `T.ra` is `round_away`."""
    return x


same_as(builtins.round, round)


@Unary
@compose(_identity, Target, operands=INTEGERS)
@native(NV, Apple, nvvm={F32: "libm.round", F64: "libm.round"}, air={F32: "libm.round"})
@operation
def round_away[F: fp](x: F) -> F:
    """Round half away from zero, keeping a float's type; an integer is already whole. Ties go away from zero, as C's
    `round` and libdevice's round do; `round` rounds ties to even. NVIDIA and Apple use their libm round, and every
    other target computes the composite: the truncation, moved one step away from zero when it is half a unit or more
    from x."""
    whole = trunc(x)
    gap = x - whole
    sign = copysign(1.0, x)  # +-1 with x's sign, signed zero included
    return where(where(gap < 0.0, -gap, gap) >= 0.5, whole + sign, whole)


@Unary
@operation
def relu[F: fp](x: F) -> F:
    """Max(x, 0); a NaN passes through."""
    return where(x < 0.0, 0.0, x)


@Unary
@operation
def gelu[F: fp](x: F) -> F:
    """X * Phi(x), the exact Gaussian form.

    Phi(x) is erfc(-x / sqrt(2)) / 2, which keeps its digits in the left tail, where 1 + erf cancels; `_erfc_corrected`
    corrects the rounding of the argument there."""
    return 0.5 * x * _erfc_corrected(-x, 4097.0, 1.2101617104478969e-08)


@Unary
@operation
def silu[F: fp](x: F) -> F:
    """X * sigmoid(x)."""
    return x / (1.0 + exp(-x))


@overload
def sigmoid[F: fp](x: F) -> F: ...


@overload
def sigmoid[F: fp, D: Rank](x: Tile[F, D]) -> Tile[F, D]: ...


@overload
def sigmoid[F: fp, D: Rank](x: Tensor[F, D]) -> Tensor[F, D]: ...


@operation
def sigmoid[F: fp](
    x: F | Tile[F] | Tensor[F],
) -> F | Tile[F] | Tensor[F]:
    """1 / (1 + e^-x)."""
    return 1.0 / (1.0 + exp(-x))


@Unary
@operation
def softplus[F: fp](x: F) -> F:
    """Log(1 + e^x), computed as max(x, 0) + log1p(e^-|x|), so the exponential never overflows."""
    return where(x > 0.0, x, 0.0) + log1p(exp(-abs(x)))


@overload
def where[E: Scalar](condition: u1 | bool, x: E | int | float, y: E | int | float) -> E: ...


@overload
def where[E: Scalar, D: Rank](condition: Tile[u1, D], x: Tile[E, D], y: Tile[E, D]) -> Tile[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tile[u1, D], x: Tile[E, D], y: E | float) -> Tile[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tensor[u1, D], x: Tensor[E, D], y: Tensor[E, D]) -> Tensor[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tensor[u1, D], x: Tensor[E, D], y: E | float) -> Tensor[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tile[u1, D], x: E | float, y: Tile[E, D]) -> Tile[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tensor[u1, D], x: E | float, y: Tensor[E, D]) -> Tensor[E, D]: ...


@overload
def where[E: Scalar, D: Rank](condition: Tile[u1, D], x: Tile[E, D], y: Tile[E, D] | E | float) -> Tile[E, D]: ...


@overload
def where[E: Scalar, D: Rank](
    condition: Tensor[u1, D], x: Tensor[E, D], y: Tensor[E, D] | E | float
) -> Tensor[E, D]: ...


@overload
def where[E: Scalar, D: Rank, R: Rank, U: Rank](
    condition: Tile[u1, D], x: Tile[E, R] | E | int | float, y: Tile[E, U] | E | int | float
) -> Tile[E]: ...


@overload
def where[E: Scalar, D: Rank, R: Rank, U: Rank](
    condition: Tensor[u1, D], x: Tensor[E, R] | E | int | float, y: Tensor[E, U] | E | int | float
) -> Tensor[E]: ...


@overload
def where[E: Scalar](
    condition: u1 | bool | Tile[u1] | Tensor[u1],
    x: E | int | float | Tile[E] | Tensor[E],
    y: E | int | float | Tile[E] | Tensor[E],
) -> E | Tile[E] | Tensor[E]: ...


@missing(
    instead="where takes a u1 condition and two values of one type: compare with <, > or ==, and convert the values"
)
@compose_aligned(_where, Target)
@declaration
def where[E: Scalar](
    condition: u1 | bool | Tile[u1] | Tensor[u1],
    x: E | int | float | Tile[E] | Tensor[E],
    y: E | int | float | Tile[E] | Tensor[E],
) -> E | Tile[E] | Tensor[E]:
    """Elementwise `x` where the condition holds, else `y`; the operands broadcast like `+`."""
    intercepted_by_capture("math.where")


@overload
def clip[S: Ordered](x: S, low: S | float, high: S | float) -> S: ...


@overload
def clip[S: Ordered, D: Rank](x: Tile[S, D], low: S | float, high: S | float) -> Tile[S, D]: ...


@overload
def clip[S: Ordered, D: Rank](x: Tensor[S, D], low: S | float, high: S | float) -> Tensor[S, D]: ...


@operation
def clip[X: Ordered](x: X | Tile[X] | Tensor[X], low: X | float, high: X | float) -> X | Tile[X] | Tensor[X]:
    """Limit each element to [low, high]; a NaN passes through."""
    return where(x < low, low, where(x > high, high, x))


@overload
def replace_lt[S: Ordered](x: S, threshold: S | float, value: S | float) -> S: ...


@overload
def replace_lt[S: Ordered, D: Rank, U: Rank](
    x: Tile[S, D], threshold: Tile[S, U] | S | float, value: Tile[S, U] | S | float
) -> Tile[S, D]: ...


@overload
def replace_lt[S: Ordered, D: Rank, U: Rank](
    x: Tensor[S, D], threshold: Tensor[S, U] | S | float, value: Tensor[S, U] | S | float
) -> Tensor[S, D]: ...


@operation
def replace_lt[X: Ordered](
    x: X | Tile[X] | Tensor[X],
    threshold: X | float | Tile[X] | Tensor[X],
    value: X | float | Tile[X] | Tensor[X],
) -> X | Tile[X] | Tensor[X]:
    """`value` where x < threshold, else x."""
    return where(x < threshold, value, x)


@overload
def replace_le[S: Ordered](x: S, threshold: S | float, value: S | float) -> S: ...


@overload
def replace_le[S: Ordered, D: Rank, U: Rank](
    x: Tile[S, D], threshold: Tile[S, U] | S | float, value: Tile[S, U] | S | float
) -> Tile[S, D]: ...


@overload
def replace_le[S: Ordered, D: Rank, U: Rank](
    x: Tensor[S, D], threshold: Tensor[S, U] | S | float, value: Tensor[S, U] | S | float
) -> Tensor[S, D]: ...


@operation
def replace_le[X: Ordered](
    x: X | Tile[X] | Tensor[X],
    threshold: X | float | Tile[X] | Tensor[X],
    value: X | float | Tile[X] | Tensor[X],
) -> X | Tile[X] | Tensor[X]:
    """`value` where x <= threshold, else x."""
    return where(x <= threshold, value, x)


@overload
def replace_gt[S: Ordered](x: S, threshold: S | float, value: S | float) -> S: ...


@overload
def replace_gt[S: Ordered, D: Rank, U: Rank](
    x: Tile[S, D], threshold: Tile[S, U] | S | float, value: Tile[S, U] | S | float
) -> Tile[S, D]: ...


@overload
def replace_gt[S: Ordered, D: Rank, U: Rank](
    x: Tensor[S, D], threshold: Tensor[S, U] | S | float, value: Tensor[S, U] | S | float
) -> Tensor[S, D]: ...


@operation
def replace_gt[X: Ordered](
    x: X | Tile[X] | Tensor[X],
    threshold: X | float | Tile[X] | Tensor[X],
    value: X | float | Tile[X] | Tensor[X],
) -> X | Tile[X] | Tensor[X]:
    """`value` where x > threshold, else x."""
    return where(x > threshold, value, x)


@overload
def replace_ge[S: Ordered](x: S, threshold: S | float, value: S | float) -> S: ...


@overload
def replace_ge[S: Ordered, D: Rank, U: Rank](
    x: Tile[S, D], threshold: Tile[S, U] | S | float, value: Tile[S, U] | S | float
) -> Tile[S, D]: ...


@overload
def replace_ge[S: Ordered, D: Rank, U: Rank](
    x: Tensor[S, D], threshold: Tensor[S, U] | S | float, value: Tensor[S, U] | S | float
) -> Tensor[S, D]: ...


@operation
def replace_ge[X: Ordered](
    x: X | Tile[X] | Tensor[X],
    threshold: X | float | Tile[X] | Tensor[X],
    value: X | float | Tile[X] | Tensor[X],
) -> X | Tile[X] | Tensor[X]:
    """`value` where x >= threshold, else x."""
    return where(x >= threshold, value, x)


@overload
def replace_eq[S: Scalar](x: S, threshold: S | float, value: S | float) -> S: ...


@overload
def replace_eq[S: Scalar, D: Rank, U: Rank](
    x: Tile[S, D], threshold: Tile[S, U] | S | float, value: Tile[S, U] | S | float
) -> Tile[S, D]: ...


@overload
def replace_eq[S: Scalar, D: Rank, U: Rank](
    x: Tensor[S, D], threshold: Tensor[S, U] | S | float, value: Tensor[S, U] | S | float
) -> Tensor[S, D]: ...


@operation
def replace_eq[X: Scalar](
    x: X | Tile[X] | Tensor[X],
    threshold: X | float | Tile[X] | Tensor[X],
    value: X | float | Tile[X] | Tensor[X],
) -> X | Tile[X] | Tensor[X]:
    """`value` where x == threshold, else x."""
    return where(x == threshold, value, x)


@overload
def replace_ne[S: Scalar](x: S, threshold: S | float, value: S | float) -> S: ...


@overload
def replace_ne[S: Scalar, D: Rank, U: Rank](
    x: Tile[S, D], threshold: Tile[S, U] | S | float, value: Tile[S, U] | S | float
) -> Tile[S, D]: ...


@overload
def replace_ne[S: Scalar, D: Rank, U: Rank](
    x: Tensor[S, D], threshold: Tensor[S, U] | S | float, value: Tensor[S, U] | S | float
) -> Tensor[S, D]: ...


@operation
def replace_ne[X: Scalar](
    x: X | Tile[X] | Tensor[X],
    threshold: X | float | Tile[X] | Tensor[X],
    value: X | float | Tile[X] | Tensor[X],
) -> X | Tile[X] | Tensor[X]:
    """`value` where x != threshold, else x."""
    return where(x != threshold, value, x)


@overload
def replace_nan[S: fp | cfp](x: S, value: S | float) -> S: ...


@overload
def replace_nan[F: fp | cfp, D: Rank, U: Rank](x: Tile[F, D], value: Tile[F, U] | F | float) -> Tile[F, D]: ...


@overload
def replace_nan[F: fp | cfp, D: Rank, U: Rank](x: Tensor[F, D], value: Tensor[F, U] | F | float) -> Tensor[F, D]: ...


@operation
def replace_nan[F: fp | cfp](
    x: F | Tile[F] | Tensor[F],
    value: F | float | Tile[F] | Tensor[F],
) -> F | Tile[F] | Tensor[F]:
    """`value` where x is NaN, else x; a complex x is one where either part is."""
    return where(x != x, value, x)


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
same_as(builtins.max, max)
same_as(builtins.min, min)


@kernel
def in_range(value: f32, minimum: f32, maximum: f32):
    """Include the lower bound and exclude the upper bound."""
    return minimum <= value and value < maximum


@kernel
def lerp(start: f32, stop: f32, fraction: f32) -> f32:
    """Linear interpolation, permitting extrapolation when the fraction is outside [0, 1]."""
    return start + (stop - start) * fraction


@kernel
def inverse_lerp(start: f32, stop: f32, value: f32) -> f32:
    """The interpolation fraction, or zero for coincident endpoints."""
    return (value - start) / (stop - start) if start != stop else f32(0.0)


@kernel
def mean(x: Vector[f32], start: u32 | int, stop: u32 | int) -> f32:
    """An empty row gives NaN (0/0), matching es-toolkit."""
    return sum(x[i] for i in range(start, stop)) / f32(stop - start)


fabs = abs  # NumPy's fabs is the float form of abs; krn's abs also takes integers and returns them
absolute = abs  # NumPy's absolute, the same object as abs
legendre_p = legendre  # scipy.special.legendre_p(n, z) is the Legendre polynomial P_n(z), as eval_legendre
arctan2 = atan2
rint = round  # round-half-to-even, as NumPy's rint
nearbyint = rint  # C's nearbyint in the default rounding mode, which is round-half-to-even, as rint
lrint = llrint  # C's lrint is the nearest integer as a long, 64 bits on this target, as llrint
lround = llround  # C's lround rounds ties away from zero, as llround
scalbn = ldexp  # C's scalbn(x, n) is x * 2**n, the same as ldexp with an integer exponent
scalbln = ldexp  # C's scalbln takes a long exponent; krn's exponent is an i32, which holds every useful one
psi = digamma  # torch.special.psi and scipy.special.psi name the digamma function
loggamma = gammaln  # the real part log|gamma(x)| for every real x: scipy's complex loggamma has no krn counterpart
# scipy.special.eval_* takes (n, x) like the polynomials here, so each eval name is the polynomial itself
eval_chebyc = chebyc
eval_chebys = chebys
eval_chebyt = chebyt
eval_chebyu = chebyu
eval_gegenbauer = gegenbauer
eval_genlaguerre = genlaguerre
eval_hermite = hermite
eval_hermitenorm = hermitenorm
eval_jacobi = jacobi
eval_laguerre = laguerre
eval_legendre = legendre
eval_sh_chebyt = sh_chebyt
eval_sh_chebyu = sh_chebyu
eval_sh_jacobi = sh_jacobi
eval_sh_legendre = sh_legendre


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
        (sqrt, complex_rows.square_root),
        (exp, complex_rows.exponential),
        (expm1, complex_rows.exponential_minus_one),
        (exp2, complex_rows.two_to_the),
        (log, complex_rows.logarithm),
        (log2, complex_rows.logarithm_base_two),
        (log10, complex_rows.logarithm_base_ten),
        (log1p, complex_rows.logarithm_of_one_plus),
        (sinh, complex_rows.hyperbolic_sine),
        (cosh, complex_rows.hyperbolic_cosine),
        (tanh, complex_rows.hyperbolic_tangent),
        (sin, complex_rows.sine),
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
    specialize(sign, Target, operands=frozenset({U1, U8, U16, U32, U64}))(integer_rows.unsigned_sign)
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


def _register_composed_halves() -> None:
    """Give `sinpi`, `cospi`, `tanpi`, `atan2` and `pow` a form in a half type, built from the functions the type
    already has (`half_composed`), on each target family with no form of the function for the type."""
    rows = (
        (sinpi, half_composed.sine_of_turns), (cospi, half_composed.cosine_of_turns),
        (tanpi, half_composed.tangent_of_turns), (atan2, half_composed.angle), (pow, half_composed.power),
    )  # fmt: skip
    for (function, body), family in itertools.product(rows, (NV, Apple, CPU)):
        own = underlying(function)
        if own is not None and (missing := _halves_without(own, family)):
            specialize(own, family, operands=missing)(plain(body))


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
_register_composed_halves()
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
