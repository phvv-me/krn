from ..._internals.forms import Power
from ..._internals.operation import native, operation
from ...compiler.dtypes import F16
from ...facts.targets import Apple
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...types.numbers.floating import fp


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
