from ...compiler.dtypes import U32
from ._base import NV, Apple, native, operation, u32, u64


@native(Apple, air={(U32, U32): "air.mul_hi.u.i32"})
@native(NV, nvvm={(U32, U32): "__nv_umulhi"})
@operation
def umulhi(x: u32, y: u32) -> u32:
    """The upper word of an unsigned 32-by-32-bit product."""
    return ((x.to(u64) * y.to(u64)) >> 32).to(u32)
