from ..._internals.forms import Power
from ._base import F16, Apple, Tensor, Tile, _libm, fp, intercepted_by_capture, native, operation


@Power
@_libm
@native(Apple, air={(F16, F16): "libm.pow"})
@operation
def pow[F: fp](
    x: F | Tile[F] | Tensor[F],
    y: F | float | Tile[F] | Tensor[F],
) -> F | Tile[F] | Tensor[F]:
    """Power x to the y through libm; a zero base to a negative power gives infinity, minus infinity for minus zero to
    an odd integer, and a negative base to a non-integer power gives NaN."""
    intercepted_by_capture("math.pow")
