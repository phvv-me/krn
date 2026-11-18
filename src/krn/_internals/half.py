"""Half precision forms: how a call of `krn.math` with a half precision operand lowers.

A float function called with an `f16` or a `bf16` operand is built in the type itself, from what the type has (owner,
2026-11-18: "build everything using the native hardware or the other functions that exist from that type already"),
and krn never computes it in a wider type for its caller. In order: a row written for the type on the target (the
device's own half function, a native instruction that takes every float type, or a row of krn on the bits or the
grid of the type: `math/half_rows.py`, `bit_rows.py`, `half_directed.py`, `half_fused.py`, `half_length.py`,
`half_composed.py`); for a function of one value, the table of every code of the type (`compiler/half_tables.py`);
and else the function's own body, run in the half type, whose arithmetic and inner calls are the type's own.

A body written for the wider floats loses digits in a half, and the math table holds the error each one reaches. The
functions of `UNHELD` are those whose body does not hold there at all: on the sample of the table it gave a result
of another kind than the true one (an infinity or a NaN for a number), or an error past 64 units of the type. A call
of one is a compile error that names the conversion to write, as is a body that cannot be captured in the type, such
as one with a literal the type cannot hold. A complex value of 2 halves, a `c32`, lowers by its rows alone.

`polyval` and `chebval` are written out as the arithmetic of the calling kernel, so they are arithmetic and not a call.
`krn.fast` and the group operations are not asked.
"""

from types import FunctionType

from ..compiler.dtypes import BF16, C32, C64, F16, F32, HALF, Dtype
from ..types.numbers.floating import FloatingPoint
from . import operation, operation_source

# written out at the call as the arithmetic of the calling body, so they have no form of their own to ask about
ARITHMETIC = ("krn.math.polyval", "krn.math.chebval")
# the functions whose own body does not hold in a half type, by the measurement of 2026-11-18 on apple_m4 and neon
UNHELD: dict[Dtype, frozenset[str]] = {
    F16: frozenset({
        "assoc_laguerre", "assoc_legendre_p", "bdtr", "bdtrc", "betainc", "betaincc", "betainccinv",
        "betaincinv", "betaln", "chdtrc", "chebyt", "chebyu", "digamma", "diric", "ellipj", "erfi", "factorial",
        "fdtr", "fdtrc", "fresnel", "gamma", "gammainccinv", "gammaincinv", "gammaln", "gegenbauer",
        "genlaguerre", "hyp1f1", "hyp2f1", "i0", "i1", "jacobi", "laguerre", "laguerre_polynomial_l",
        "legendre", "legendre_polynomial_p", "nbdtr", "nbdtrc", "polygamma", "rgamma", "sh_chebyt", "sh_chebyu",
        "sh_jacobi", "sh_legendre", "shifted_chebyshev_polynomial_t", "shifted_chebyshev_polynomial_u",
        "shifted_chebyshev_polynomial_v", "shifted_chebyshev_polynomial_w", "sph_legendre_p", "stdtr",
        "stirling2", "yv", "zeta", "zetac",
    }),
    # `multigammaln` is here for another reason: its body in bf16 makes LLVM's x86 back end abort the process
    BF16: frozenset({
        "airy", "airy_ai", "airye", "assoc_laguerre", "bdtr", "bdtrc", "betainc", "betaincc", "betainccinv",
        "betaincinv", "betaln", "chebyshev_polynomial_t", "chebyshev_polynomial_w", "chebyt", "diric", "ellipj",
        "factorial", "fdtr", "fdtrc", "gamma", "gdtrc", "gegenbauer", "genlaguerre", "hermite",
        "hermite_polynomial_h", "hermite_polynomial_he", "hyp0f1", "hyperu", "j1", "jacobi", "jv", "laguerre",
        "laguerre_polynomial_l", "legendre", "legendre_polynomial_p", "multigammaln", "nbdtr", "nbdtrc",
        "sh_chebyt", "sh_jacobi", "sh_legendre", "shifted_chebyshev_polynomial_t",
        "shifted_chebyshev_polynomial_u", "shifted_chebyshev_polynomial_v", "stdtr", "stirling2", "y1", "yn",
        "yv",
    }),
}  # fmt: skip


def is_unheld(function: FunctionType, dtype: Dtype) -> bool:
    """Whether the own body of `function` does not hold in the half type `dtype`, so a call with no row is refused."""
    return function.__qualname__ in UNHELD.get(dtype, frozenset())


def wider_of(key: operation.Key, dtype: Dtype) -> Dtype | None:
    """The type the refusal of the call `key` names for a half precision operand of `dtype`, which has no row in
    `dtype` on its target; None where the call has one, or is no float function's."""
    table, function, family = key.table, key.function, type(key.target)
    strict = table.numerics is not operation.Numerics.FAST and table.collective is None
    if not strict or function in map(operation_source.named_function, ARITHMETIC):
        return None
    if dtype == C32:
        own = operation.names_type(function, C32, family)
        return C64 if not own and operation.names_type(function, C64, family) else None
    if dtype not in HALF or not _is_float_function(function):
        return None
    return None if operation.has_row_for(function, dtype, family) else F32


def _is_float_function(function: FunctionType) -> bool:
    """Whether a function is about floats alone: a float class bounds one of its type parameters."""
    bounds = (getattr(parameter, "__bound__", None) for parameter in function.__type_params__)
    return any(isinstance(bound, type) and issubclass(bound, FloatingPoint) for bound in bounds)
