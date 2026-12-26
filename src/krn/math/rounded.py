"""The directed forms of the arithmetic operations, which `math.add(a, b, T.rd)` and its kin select.

NVIDIA prints one instruction for each in float32. Every other type and target composes them from the results rounded
down (`directed`, and `half_directed` for the halves)."""

from .. import math
from .._internals.operation import native, operation
from ..compiler.dtypes import F32
from ..facts.targets import NV
from ..types.numbers.floating import fp
from .directed import fused_down, product_down, quotient_down, root_down, root_up, sum_down, turned


@native(NV, nvvm={(F32, F32): "rounded.add_rd"})
@operation
def add_rd[F: fp](a: F, b: F) -> F:
    """The sum rounded toward minus infinity. An exact zero sum is -0 unless both operands are +0."""
    return sum_down(a, b)


@native(NV, nvvm={(F32, F32): "rounded.add_ru"})
@operation
def add_ru[F: fp](a: F, b: F) -> F:
    """The sum rounded toward plus infinity. An exact zero sum is +0 unless both operands are -0."""
    return -add_rd(-a, -b)


@native(NV, nvvm={(F32, F32): "rounded.add_rz"})
@operation
def add_rz[F: fp](a: F, b: F) -> F:
    """The sum rounded toward zero. An exact zero sum is +0 unless both operands are -0."""
    nearest = a + b
    return turned(add_rd(turned(a, nearest), turned(b, nearest)), nearest)


@operation
def sub_rd[F: fp](a: F, b: F) -> F:
    """The difference rounded toward minus infinity."""
    return add_rd(a, -b)


@operation
def sub_ru[F: fp](a: F, b: F) -> F:
    """The difference rounded toward plus infinity."""
    return add_ru(a, -b)


@operation
def sub_rz[F: fp](a: F, b: F) -> F:
    """The difference rounded toward zero."""
    return add_rz(a, -b)


@native(NV, nvvm={(F32, F32): "rounded.mul_rd"})
@operation
def mul_rd[F: fp](a: F, b: F) -> F:
    """The product rounded toward minus infinity."""
    return product_down(a, b)


@native(NV, nvvm={(F32, F32): "rounded.mul_ru"})
@operation
def mul_ru[F: fp](a: F, b: F) -> F:
    """The product rounded toward plus infinity."""
    return -mul_rd(-a, b)


@native(NV, nvvm={(F32, F32): "rounded.mul_rz"})
@operation
def mul_rz[F: fp](a: F, b: F) -> F:
    """The product rounded toward zero."""
    nearest = a * b
    return turned(mul_rd(turned(a, nearest), b), nearest)


@native(NV, nvvm={(F32, F32): "rounded.div_rd"})
@operation
def div_rd[F: fp](a: F, b: F) -> F:
    """The quotient rounded toward minus infinity."""
    return quotient_down(a, b)


@native(NV, nvvm={(F32, F32): "rounded.div_ru"})
@operation
def div_ru[F: fp](a: F, b: F) -> F:
    """The quotient rounded toward plus infinity."""
    return -div_rd(-a, b)


@native(NV, nvvm={(F32, F32): "rounded.div_rz"})
@operation
def div_rz[F: fp](a: F, b: F) -> F:
    """The quotient rounded toward zero."""
    nearest = a / b
    return turned(div_rd(turned(a, nearest), b), nearest)


@native(NV, nvvm={F32: "rounded.sqrt_rd"})
@operation
def sqrt_rd[F: fp](x: F) -> F:
    """The square root rounded toward minus infinity."""
    return root_down(x)


@native(NV, nvvm={F32: "rounded.sqrt_ru"})
@operation
def sqrt_ru[F: fp](x: F) -> F:
    """The square root rounded toward plus infinity."""
    return root_up(x)


@native(NV, nvvm={F32: "rounded.sqrt_rz"})
@operation
def sqrt_rz[F: fp](x: F) -> F:
    """The square root rounded toward zero, which for a root is toward minus infinity."""
    return sqrt_rd(x)


@native(NV, nvvm={F32: "rounded.rcp_rd"})
@operation
def recip_rd[F: fp](x: F) -> F:
    """The reciprocal rounded toward minus infinity."""
    return div_rd(x.dtype(1.0), x)


@native(NV, nvvm={F32: "rounded.rcp_ru"})
@operation
def recip_ru[F: fp](x: F) -> F:
    """The reciprocal rounded toward plus infinity."""
    return div_ru(x.dtype(1.0), x)


@native(NV, nvvm={F32: "rounded.rcp_rz"})
@operation
def recip_rz[F: fp](x: F) -> F:
    """The reciprocal rounded toward zero."""
    return div_rz(x.dtype(1.0), x)


@native(NV, nvvm={(F32, F32, F32): "rounded.fma_rd"})
@operation
def fma_rd[F: fp](a: F, b: F, c: F) -> F:
    """The fused a * b + c rounded toward minus infinity. An exact zero is -0 unless both terms are +0."""
    return fused_down(a, b, c)


@native(NV, nvvm={(F32, F32, F32): "rounded.fma_ru"})
@operation
def fma_ru[F: fp](a: F, b: F, c: F) -> F:
    """The fused a * b + c rounded toward plus infinity. An exact zero is +0 unless both terms are -0."""
    return -fma_rd(-a, b, -c)


@native(NV, nvvm={(F32, F32, F32): "rounded.fma_rz"})
@operation
def fma_rz[F: fp](a: F, b: F, c: F) -> F:
    """The fused a * b + c rounded toward zero. An exact zero is +0 unless both terms are -0."""
    nearest = math.fma(a, b, c)
    return turned(fma_rd(turned(a, nearest), b, turned(c, nearest)), nearest)
