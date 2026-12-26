from ...compiler.dtypes import BF16
from .. import cte
from ._base import AMD, CPU, F16, NV, Apple, Versioned, _libm, bf16, f16, f32, fp, native, operation, u16, u64
from ._half_exact import _half_exact
from ._half_settled import _half_settled
from .bitcast import bitcast
from .functions import _half_log2_scaled
from .log2 import log2

LOG10_2 = 0.3010299956639812


@Versioned
@_libm
@native(NV, nvvm={F16: "libm.log10", BF16: "libm.log10"})
@operation
def log10[F: fp](x: F) -> F:
    """Base-ten logarithm; zero gives minus infinity, a negative argument and NaN give NaN, and infinity gives
    infinity."""
    return log2(x) * LOG10_2


log10.within(f32, approx={Apple: 3.9}, precise={NV: 2.1, Apple: 3, CPU: 2.04})


@log10.on(NV | Apple | AMD, method="approx")
def _(x: f32):
    """The approximate base-ten logarithm on a GPU: the approximate base-two one, times log10(2)."""
    return log2(x) * LOG10_2


@log10.on
def _(x: f16 | bf16):
    """The base-ten logarithm, the base-two one times log10(2), of a half on a device with no function for the type."""
    return _half_log2_scaled(x, u64(cte.log10_2.scaled(62)))


@log10.on(CPU)
def _(x: f16 | bf16):
    """The base-ten logarithm of a half on a CPU, exact on every code."""
    return _half_exact(x, function=log10)


@log10.on(Apple)
def _(x: bf16):
    """The base-ten logarithm of a bf16 on an Apple GPU, which has no f64 and reads a subnormal as zero."""
    fast = log10(x.to(f32))
    settled = (bitcast(x, u16) & 0x7F80) != 0 and _half_settled(fast, x)
    return fast.to(x.dtype) if settled else _half_log2_scaled(x, u64(cte.log10_2.scaled(62)))
