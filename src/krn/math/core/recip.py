from ..._internals.forms import Rounded
from ..._internals.operation import FLOAT32_64
from ...compiler.ir import Fn, Math
from ._base import AMD, CPU, F32, NV, Apple, Expr, Services, Span, bf16, compose, f32, fp, native, operation, u16
from ._lanes import _lanes
from ._operand_sets import Shape, _elementwise
from .bitcast import bitcast


def _recip(_: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    return Math(_lanes(operands[0].dtype, shape), Fn.RECIPROCAL, operands, span=span)


@Rounded
@_elementwise
@native(
    NV,
    Apple,
    AMD,
    method="approx",
    nvvm={F32: "nv.fast_recip"},
    air={F32: "apple.fast_recip"},
    amdgpu={F32: "amd.fast_recip"},
)
@compose(_recip, NV, Apple, operands=FLOAT32_64)
@operation
def recip[F: fp](x: F) -> F:
    """IEEE 1 / x, correctly rounded; 1 / 0 returns infinity, never an exception."""
    return 1.0 / x


recip.within(f32, approx={NV: 1, Apple: 0.72}, precise={NV: 0.5, Apple: 0.5, CPU: 0.5})


@recip.on(Apple)
def _(x: bf16):
    """The reciprocal of a bf16 on an Apple GPU: the f32 function, rounded once."""
    word = bitcast(x, u16)
    result = recip(x.to(f32)).to(x.dtype)
    if (word & 0x7F80) == 0 and (word & 0x007F) != 0:
        above = (1.0 / (word & 0x007F).to(f32) * 7.378697629483821e19 * 1.4757395258967641e20).to(x.dtype)
        result = -above if word > 0x8000 else above
    return result
