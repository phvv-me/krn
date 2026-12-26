from ...compiler.dtypes import BF16
from .. import cte
from ._base import AMD, CPU, F16, NV, Apple, Versioned, _libm, bf16, f16, f32, fp, i32, native, operation, u64
from ._half_exact import _half_exact
from ._half_exp2_scaled import _half_exp2_scaled
from ._half_settled import _half_settled
from .exp2 import exp2

LOG2_10 = 3.321928094887362


@Versioned
@_libm
@native(NV, nvvm={F16: "libm.exp10", BF16: "libm.exp10"})
@operation
def exp10[F: fp](x: F) -> F:
    """IEEE base-ten exponential; overflow returns infinity, never an exception."""
    return exp2(x * LOG2_10)


exp10.within(f32, approx={NV: 79, Apple: 76}, precise={NV: 2.07, Apple: 1.6, CPU: 0.52})


@exp10.on(NV | Apple | AMD, method="approx")
def _(x: f32):
    """The approximate 10**x on a GPU: 2 to the power of one product."""
    return exp2(x * LOG2_10)


@exp10.on
def _(x: f16 | bf16):
    """10**x of a half on a device with no function for the type, on the integers of its bits."""
    return _half_exp2_scaled(x, u64(cte.log2_10.scaled(51)), i32(51))


@exp10.on(CPU)
def _(x: f16 | bf16):
    """10**x of a half on a CPU, exact on every code."""
    return _half_exact(x, function=exp10)


@exp10.on(Apple)
def _(x: bf16):
    """10**x of a bf16 on an Apple GPU, which has no f64."""
    fast = exp10(x.to(f32))
    return fast.to(x.dtype) if _half_settled(fast, x) else _half_exp2_scaled(x, u64(cte.log2_10.scaled(51)), i32(51))
