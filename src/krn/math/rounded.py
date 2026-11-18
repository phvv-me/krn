"""The operations a rounding mode selects: `math.add(a, b, T.rd)` lowers as `add_rd` here does.

Each is the float32 operation rounded toward one side. `krn.math` names them as the modes of `add`, `sub`, `mul`,
`div`, `fma`, `recip` and `sqrt`, and registers on them the rows of the other float types (`half_directed`,
`half_fused`, `wide_rows`); a mode of `sqrt` or `recip` of a half is a table of every code.
None is public.
"""

from .. import math
from .._internals.operation import native, operation
from ..compiler.dtypes import F32
from ..facts.targets import NV
from ..types.numbers.floating import fp
from .directed import (
    _fma_down,
    _fma_toward_zero,
    _fma_up,
    _product_down,
    _product_toward_zero,
    _product_up,
    _quotient_down,
    _quotient_toward_zero,
    _quotient_up,
    _root_down,
    _root_up,
    _sum_down,
    _sum_toward_zero,
    _sum_up,
)


@native(NV, nvvm={(F32, F32): "rounded.add_rd"})
@operation
def add_rd[F: fp](a: F, b: F) -> F:
    """The float32 sum rounded toward minus infinity: the largest float32 not above a + b.
    An exact zero sum is -0 unless both operands are +0. NVIDIA prints its rounded row; the rest compose the error."""
    return _sum_down(a, b)


@native(NV, nvvm={(F32, F32): "rounded.add_ru"})
@operation
def add_ru[F: fp](a: F, b: F) -> F:
    """The float32 sum rounded toward plus infinity: the smallest float32 not below a + b. An exact zero sum is +0
    unless both operands are -0. NVIDIA prints its rounded row; other targets compose the sum from its exact error."""
    return _sum_up(a, b)


@native(NV, nvvm={(F32, F32): "rounded.add_rz"})
@operation
def add_rz[F: fp](a: F, b: F) -> F:
    """The float32 sum rounded toward zero. An exact zero sum is +0 unless both operands are -0. NVIDIA prints its
    rounded row; other targets compose the sum from its exact error."""
    return _sum_toward_zero(a, b)


@operation
def sub_rd[F: fp](a: F, b: F) -> F:
    """The difference rounded toward minus infinity.

    It is the sum of a and the negation of b, which is exact."""
    return add_rd(a, -b)


@operation
def sub_ru[F: fp](a: F, b: F) -> F:
    """The difference rounded toward plus infinity.

    It is the sum of a and the negation of b, which is exact."""
    return add_ru(a, -b)


@operation
def sub_rz[F: fp](a: F, b: F) -> F:
    """The difference rounded toward zero.

    It is the sum of a and the negation of b, which is exact."""
    return add_rz(a, -b)


@native(NV, nvvm={(F32, F32): "rounded.mul_rd"})
@operation
def mul_rd[F: fp](a: F, b: F) -> F:
    """The float32 product rounded toward minus infinity: the largest float32 not above a * b. NVIDIA prints its rounded
    row; other targets compose the product from its exact error. A subnormal result is the open range (directed.py)."""
    return _product_down(a, b)


@native(NV, nvvm={(F32, F32): "rounded.mul_ru"})
@operation
def mul_ru[F: fp](a: F, b: F) -> F:
    """The float32 product rounded toward plus infinity: the smallest float32 not below a * b. NVIDIA prints its rounded
    row; other targets compose the product from its exact error. A subnormal result is the open range (directed.py)."""
    return _product_up(a, b)


@native(NV, nvvm={(F32, F32): "rounded.mul_rz"})
@operation
def mul_rz[F: fp](a: F, b: F) -> F:
    """The float32 product rounded toward zero. NVIDIA prints its rounded row; other targets compose it from the
    exact error. A subnormal result is the open range (directed.py)."""
    return _product_toward_zero(a, b)


@native(NV, nvvm={(F32, F32): "rounded.div_rd"})
@operation
def div_rd[F: fp](a: F, b: F) -> F:
    """The float32 quotient rounded toward minus infinity: the largest float32 at most a / b. NVIDIA prints its
    rounded row; other targets compose it from the exact residual. A subnormal result is open (directed.py)."""
    return _quotient_down(a, b)


@native(NV, nvvm={(F32, F32): "rounded.div_ru"})
@operation
def div_ru[F: fp](a: F, b: F) -> F:
    """The float32 quotient rounded toward plus infinity: the smallest float32 at least a / b. NVIDIA prints its
    rounded row; other targets compose it from the exact residual. A subnormal result is open (directed.py)."""
    return _quotient_up(a, b)


@native(NV, nvvm={(F32, F32): "rounded.div_rz"})
@operation
def div_rz[F: fp](a: F, b: F) -> F:
    """The float32 quotient rounded toward zero. NVIDIA prints its rounded row; other targets compose the quotient from
    its exact residual. A subnormal result is the open range (directed.py)."""
    return _quotient_toward_zero(a, b)


@native(NV, nvvm={F32: "rounded.sqrt_rd"})
@operation
def sqrt_rd[F: fp](x: F) -> F:
    """The float32 square root rounded toward minus infinity: the largest float32 not above sqrt(x). NVIDIA prints its
    rounded row; other targets compose the root from its exact residual. A root that is subnormal is not yet handled."""
    return _root_down(x, math.sqrt(x))


@native(NV, nvvm={F32: "rounded.sqrt_ru"})
@operation
def sqrt_ru[F: fp](x: F) -> F:
    """The float32 square root rounded toward plus infinity: the smallest float32 not below sqrt(x). NVIDIA prints its
    rounded row; other targets compose the root from its exact residual. A root that is subnormal is not yet handled."""
    return _root_up(x, math.sqrt(x))


@native(NV, nvvm={F32: "rounded.sqrt_rz"})
@operation
def sqrt_rz[F: fp](x: F) -> F:
    """The float32 square root rounded toward zero, which for a root is the rounding toward minus infinity. NVIDIA
    prints its rounded row; other targets compose the root from its exact residual."""
    return _root_down(x, math.sqrt(x))


@native(NV, nvvm={F32: "rounded.rcp_rd"})
@operation
def recip_rd[F: fp](x: F) -> F:
    """The float32 reciprocal rounded toward minus infinity: the largest float32 not above 1 / x. NVIDIA prints its
    rounded row; other targets compose it as the quotient 1 / x. A subnormal result is the open range (directed.py)."""
    return _quotient_down(x.dtype(1.0), x)


@native(NV, nvvm={F32: "rounded.rcp_ru"})
@operation
def recip_ru[F: fp](x: F) -> F:
    """The float32 reciprocal rounded toward plus infinity: the smallest float32 not below 1 / x. NVIDIA prints its
    rounded row; other targets compose it as the quotient 1 / x. A subnormal result is the open range (directed.py)."""
    return _quotient_up(x.dtype(1.0), x)


@native(NV, nvvm={F32: "rounded.rcp_rz"})
@operation
def recip_rz[F: fp](x: F) -> F:
    """The float32 reciprocal rounded toward zero. NVIDIA prints its rounded row; other targets compose it as the
    quotient 1 / x. A subnormal result is the open range (directed.py)."""
    return _quotient_toward_zero(x.dtype(1.0), x)


@native(NV, nvvm={(F32, F32, F32): "rounded.fma_rd"})
@operation
def fma_rd[F: fp](a: F, b: F, c: F) -> F:
    """The float32 fused a * b + c rounded toward minus infinity. NVIDIA prints its rounded row; other targets compose
    the value from exact three-term sums. Overflow and results below 2**-100 are not handled yet (directed.py)."""
    return _fma_down(a, b, c)


@native(NV, nvvm={(F32, F32, F32): "rounded.fma_ru"})
@operation
def fma_ru[F: fp](a: F, b: F, c: F) -> F:
    """The float32 fused a * b + c rounded toward plus infinity. NVIDIA prints its rounded row; other targets compose
    the value from exact three-term sums. Overflow and results below 2**-100 are not handled yet (directed.py)."""
    return _fma_up(a, b, c)


@native(NV, nvvm={(F32, F32, F32): "rounded.fma_rz"})
@operation
def fma_rz[F: fp](a: F, b: F, c: F) -> F:
    """The float32 fused a * b + c rounded toward zero. NVIDIA prints its rounded row; other targets compose the value
    from exact three-term sums. Overflow and results below 2**-100 are not handled yet (directed.py)."""
    return _fma_toward_zero(a, b, c)
