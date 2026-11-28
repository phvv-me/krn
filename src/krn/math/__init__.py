"""Typed kernel math: a float function returns the IEEE result for an invalid or pole argument (NaN or infinity), and
integer division by zero raises ZeroDivisionError. Integer overflow raises only in the `checked_*` forms, since plain
integer operators wrap. The selecting and sign operations, float-to-float conversion, the comparisons and
the NaN predicates pass a NaN through instead."""

from ..frontend.iteration import sum
from ..frontend.scopes import brev, clz, ffs, popc
from . import cte as cte
from .core import _registration as _registration
from .core._elementwise_constants import conjugate, degrees, radians
from .core._native_row import _native_row as _native_row
from .core.abs import abs
from .core.abs import abs as fabs
from .core.abs_diff import abs_diff
from .core.absolute_difference import absolute_difference as absolute_difference
from .core.absolute_result import absolute_result as absolute_result
from .core.acos import acos
from .core.acosh import acosh
from .core.add import add
from .core.agm import agm
from .core.ai_zeros import ai_zeros
from .core.airy import airy
from .core.airy_ai import airy_ai
from .core.airye import airye
from .core.amax import amax
from .core.amin import amin
from .core.angle import angle
from .core.asin import asin
from .core.asinh import asinh
from .core.assoc_laguerre import assoc_laguerre
from .core.assoc_legendre_p import assoc_legendre_p
from .core.atan import atan
from .core.atan2 import atan2
from .core.atanh import atanh
from .core.avg import avg
from .core.bdtr import bdtr
from .core.bdtrc import bdtrc
from .core.beta import beta
from .core.betainc import betainc
from .core.betaincc import betaincc
from .core.betainccinv import betainccinv
from .core.betaincinv import betaincinv
from .core.betaln import betaln
from .core.bfe import bfe
from .core.bfi import bfi
from .core.bi_zeros import bi_zeros
from .core.binom import binom
from .core.bitcast import bitcast
from .core.bitwise_count import bitwise_count
from .core.boxcox import boxcox
from .core.boxcox1p import boxcox1p
from .core.bswap16 import bswap16
from .core.bswap32 import bswap32
from .core.bswap64 import bswap64
from .core.byte_perm import byte_perm
from .core.cbrt import cbrt
from .core.cdiv import cdiv
from .core.ceil import ceil
from .core.chdtr import chdtr
from .core.chdtrc import chdtrc
from .core.chebval import chebval
from .core.chebyc import chebyc
from .core.chebys import chebys
from .core.chebyshev_polynomial_t import chebyshev_polynomial_t
from .core.chebyshev_polynomial_u import chebyshev_polynomial_u
from .core.chebyshev_polynomial_v import chebyshev_polynomial_v
from .core.chebyshev_polynomial_w import chebyshev_polynomial_w
from .core.chebyt import chebyt
from .core.chebyu import chebyu
from .core.checked_abs import checked_abs
from .core.checked_add import checked_add
from .core.checked_cast import checked_cast
from .core.checked_mul import checked_mul
from .core.checked_neg import checked_neg
from .core.checked_shl import checked_shl
from .core.checked_sub import checked_sub
from .core.clip import clip
from .core.comb import comb
from .core.conj import conj
from .core.constants import e, inf, nan, pi, tau
from .core.copysign import copysign
from .core.cos import cos
from .core.cosdg import cosdg
from .core.cosh import cosh
from .core.cosm1 import cosm1
from .core.cospi import cospi
from .core.cotdg import cotdg
from .core.dawsn import dawsn
from .core.deg2rad import deg2rad
from .core.deinterleave_bits import deinterleave_bits
from .core.digamma import digamma
from .core.digamma import digamma as psi
from .core.diric import diric
from .core.div import div
from .core.double_as_longlong import double_as_longlong
from .core.dp2a_hi import dp2a_hi
from .core.dp2a_lo import dp2a_lo
from .core.dp4a import dp4a
from .core.ellip_harm import ellip_harm
from .core.ellip_harm_2 import ellip_harm_2
from .core.ellip_normal import ellip_normal
from .core.ellipe import ellipe
from .core.ellipeinc import ellipeinc
from .core.ellipj import ellipj
from .core.ellipk import ellipk
from .core.ellipkinc import ellipkinc
from .core.ellipkm1 import ellipkm1
from .core.elliprc import elliprc
from .core.elliprd import elliprd
from .core.elliprf import elliprf
from .core.elliprg import elliprg
from .core.elliprj import elliprj
from .core.entr import entr
from .core.erf import erf
from .core.erfc import erfc
from .core.erfcinv import erfcinv
from .core.erfcx import erfcx
from .core.erfi import erfi
from .core.erfinv import erfinv
from .core.exp import exp
from .core.exp1 import exp1
from .core.exp2 import exp2
from .core.exp10 import exp10
from .core.expi import expi
from .core.expit import expit
from .core.expm1 import expm1
from .core.expn import expn
from .core.exprel import exprel
from .core.factorial import factorial
from .core.factorial2 import factorial2
from .core.factorialk import factorialk
from .core.fdim import fdim
from .core.fdtr import fdtr
from .core.fdtrc import fdtrc
from .core.float_as_int import float_as_int
from .core.float_as_uint import float_as_uint
from .core.float_power import float_power
from .core.floor import floor
from .core.fma import fma
from .core.fmax import fmax
from .core.fmin import fmin
from .core.fmod import fmod
from .core.fns import fns
from .core.fresnel import fresnel
from .core.frexp import frexp
from .core.funnelshift_l import funnelshift_l
from .core.funnelshift_lc import funnelshift_lc
from .core.funnelshift_r import funnelshift_r
from .core.funnelshift_rc import funnelshift_rc
from .core.gamma import gamma
from .core.gamma import gamma as Γ
from .core.gammainc import gammainc
from .core.gammaincc import gammaincc
from .core.gammainccinv import gammainccinv
from .core.gammaincinv import gammaincinv
from .core.gammaln import gammaln
from .core.gammaln import gammaln as loggamma
from .core.gammasgn import gammasgn
from .core.gcd import gcd
from .core.gdtr import gdtr
from .core.gdtrc import gdtrc
from .core.gegenbauer import gegenbauer
from .core.gelu import gelu
from .core.genlaguerre import genlaguerre
from .core.hadd import hadd
from .core.heaviside import heaviside
from .core.hermite import hermite
from .core.hermite_polynomial_h import hermite_polynomial_h
from .core.hermite_polynomial_he import hermite_polynomial_he
from .core.hermitenorm import hermitenorm
from .core.huber import huber
from .core.hyp0f1 import hyp0f1
from .core.hyp1f1 import hyp1f1
from .core.hyp2f1 import hyp2f1
from .core.hyperu import hyperu
from .core.hypot import hypot
from .core.i0 import i0
from .core.i0e import i0e
from .core.i1 import i1
from .core.i1e import i1e
from .core.ilogb import ilogb
from .core.imag import imag
from .core.in_range import in_range as in_range
from .core.int_as_float import int_as_float
from .core.interleave_bits import interleave_bits
from .core.inv_boxcox import inv_boxcox
from .core.inv_boxcox1p import inv_boxcox1p
from .core.inverse_lerp import inverse_lerp as inverse_lerp
from .core.is_ import is_
from .core.isfinite import isfinite
from .core.isinf import isinf
from .core.isnan import isnan
from .core.iv import iv
from .core.j0 import j0
from .core.j1 import j1
from .core.jacobi import jacobi
from .core.jn import jn
from .core.jn_zeros import jn_zeros
from .core.jnjnp_zeros import jnjnp_zeros
from .core.jnp_zeros import jnp_zeros
from .core.jnyn_zeros import jnyn_zeros
from .core.jv import jv
from .core.k0 import k0
from .core.k1 import k1
from .core.kl_div import kl_div
from .core.kn import kn
from .core.kv import kv
from .core.laguerre import laguerre
from .core.laguerre_polynomial_l import laguerre_polynomial_l
from .core.lambertw import lambertw
from .core.lambertw_minus_one import lambertw_minus_one
from .core.lcm import lcm
from .core.ldexp import ldexp
from .core.ldexp import ldexp as scalbln
from .core.ldexp import ldexp as scalbn
from .core.legendre import legendre
from .core.legendre_polynomial_p import legendre_polynomial_p
from .core.lerp import lerp as lerp
from .core.llrint import llrint
from .core.llrint import llrint as lrint
from .core.llround import llround
from .core.llround import llround as lround
from .core.log import log
from .core.log1p import log1p
from .core.log2 import log2
from .core.log10 import log10
from .core.log_expit import log_expit
from .core.log_ndtr import log_ndtr
from .core.log_softmax import log_softmax
from .core.logaddexp import logaddexp
from .core.logaddexp2 import logaddexp2
from .core.logb import logb
from .core.logit import logit
from .core.logsumexp import logsumexp
from .core.longlong_as_double import longlong_as_double
from .core.lop3 import lop3
from .core.lpmv import lpmv
from .core.lqmn import lqmn
from .core.lqn import lqn
from .core.mathieu_a import mathieu_a
from .core.mathieu_b import mathieu_b
from .core.mathieu_cem import mathieu_cem
from .core.mathieu_sem import mathieu_sem
from .core.max import max
from .core.mean import mean
from .core.mean_abs import mean_abs
from .core.min import min
from .core.modf import modf
from .core.morton2 import morton2
from .core.mul import mul
from .core.mul24 import mul24
from .core.mul64hi import mul64hi
from .core.mulhi import mulhi
from .core.multigammaln import multigammaln
from .core.nbdtr import nbdtr
from .core.nbdtrc import nbdtrc
from .core.ndtr import ndtr
from .core.ndtri import ndtri
from .core.ndtri_exp import ndtri_exp
from .core.nextafter import nextafter
from .core.norm3d import norm3d
from .core.norm4d import norm4d
from .core.obl_ang1 import obl_ang1
from .core.obl_ang1_cv import obl_ang1_cv
from .core.obl_cv import obl_cv
from .core.owens_t import owens_t
from .core.pack import pack
from .core.packed_rows import packed_rows as packed_rows
from .core.pbdv import pbdv
from .core.pbvv import pbvv
from .core.pbwa import pbwa
from .core.pdtr import pdtr
from .core.pdtrc import pdtrc
from .core.perm import perm
from .core.poch import poch
from .core.polygamma import polygamma
from .core.polyval import polyval
from .core.pow import pow
from .core.powm1 import powm1
from .core.pro_ang1 import pro_ang1
from .core.pro_ang1_cv import pro_ang1_cv
from .core.pro_cv import pro_cv
from .core.pseudo_huber import pseudo_huber
from .core.ptp import ptp
from .core.rad2deg import rad2deg
from .core.radian import radian
from .core.rcbrt import rcbrt
from .core.real import real
from .core.recip import recip
from .core.rel_entr import rel_entr
from .core.relu import relu
from .core.remainder import remainder
from .core.remquo import remquo
from .core.replace_eq import replace_eq
from .core.replace_ge import replace_ge
from .core.replace_gt import replace_gt
from .core.replace_le import replace_le
from .core.replace_lt import replace_lt
from .core.replace_nan import replace_nan
from .core.replace_ne import replace_ne
from .core.rgamma import rgamma
from .core.rhypot import rhypot
from .core.rms import rms
from .core.rnorm3d import rnorm3d
from .core.rnorm4d import rnorm4d
from .core.roots_chebyc import roots_chebyc
from .core.roots_chebys import roots_chebys
from .core.roots_chebyt import roots_chebyt
from .core.roots_chebyu import roots_chebyu
from .core.roots_gegenbauer import roots_gegenbauer
from .core.roots_genlaguerre import roots_genlaguerre
from .core.roots_hermite import roots_hermite
from .core.roots_hermitenorm import roots_hermitenorm
from .core.roots_jacobi import roots_jacobi
from .core.roots_laguerre import roots_laguerre
from .core.roots_legendre import roots_legendre
from .core.roots_sh_chebyt import roots_sh_chebyt
from .core.roots_sh_chebyu import roots_sh_chebyu
from .core.roots_sh_jacobi import roots_sh_jacobi
from .core.roots_sh_legendre import roots_sh_legendre
from .core.round import round
from .core.round import round as nearbyint
from .core.round import round as rint
from .core.round_away import round_away as round_away
from .core.rsqrt import rsqrt
from .core.sad import sad
from .core.saturating_add import saturating_add
from .core.saturating_sub import saturating_sub
from .core.sh_chebyt import sh_chebyt
from .core.sh_chebyu import sh_chebyu
from .core.sh_jacobi import sh_jacobi
from .core.sh_legendre import sh_legendre
from .core.shichi import shichi
from .core.shifted_chebyshev_polynomial_t import shifted_chebyshev_polynomial_t
from .core.shifted_chebyshev_polynomial_u import shifted_chebyshev_polynomial_u
from .core.shifted_chebyshev_polynomial_v import shifted_chebyshev_polynomial_v
from .core.shifted_chebyshev_polynomial_w import shifted_chebyshev_polynomial_w
from .core.sici import sici
from .core.sigmoid import sigmoid
from .core.sign import sign
from .core.signbit import signbit
from .core.silu import silu
from .core.sin import sin
from .core.sinc import sinc
from .core.sincos import sincos
from .core.sincospi import sincospi
from .core.sindg import sindg
from .core.sinh import sinh
from .core.sinpi import sinpi
from .core.softmax import softmax
from .core.softplus import softplus
from .core.spacing import spacing
from .core.spence import spence
from .core.sph_legendre_p import sph_legendre_p
from .core.sqrt import sqrt
from .core.square import square
from .core.std import std
from .core.stdtr import stdtr
from .core.stirling2 import stirling2
from .core.sub import sub
from .core.tan import tan
from .core.tandg import tandg
from .core.tanh import tanh
from .core.tanpi import tanpi
from .core.trunc import trunc
from .core.uhadd import uhadd
from .core.uint_as_float import uint_as_float
from .core.umul24 import umul24
from .core.umul64hi import umul64hi
from .core.umulhi import umulhi
from .core.unpack import unpack
from .core.usad import usad
from .core.var import var
from .core.voigt_profile import voigt_profile
from .core.vsads import vsads
from .core.vsadu import vsadu
from .core.where import where
from .core.wrightomega import wrightomega
from .core.xlog1py import xlog1py
from .core.xlogy import xlogy
from .core.y0 import y0
from .core.y0_zeros import y0_zeros
from .core.y1 import y1
from .core.y1_zeros import y1_zeros
from .core.y1p_zeros import y1p_zeros
from .core.yn import yn
from .core.yn_zeros import yn_zeros
from .core.ynp_zeros import ynp_zeros
from .core.yv import yv
from .core.zeta import zeta
from .core.zetac import zetac

__all__ = [
    "Γ",
    "abs",
    "abs_diff",
    "acos",
    "acosh",
    "add",
    "agm",
    "ai_zeros",
    "airy",
    "airy_ai",
    "airye",
    "amax",
    "amin",
    "angle",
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
    "cte",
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
    "legendre_polynomial_p",
    "llrint",
    "llround",
    "log",
    "log1p",
    "log2",
    "log10",
    "log_expit",
    "log_ndtr",
    "log_softmax",
    "logaddexp",
    "logaddexp2",
    "logb",
    "loggamma",
    "logit",
    "logsumexp",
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
    "mean",
    "mean_abs",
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
    "ptp",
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
    "rms",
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
    "softmax",
    "softplus",
    "spacing",
    "spence",
    "sph_legendre_p",
    "sqrt",
    "square",
    "std",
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
    "var",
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
