from typing import overload

from ..._internals.operation import operation
from ...frontend.declarations import intercepted_by_capture
from ...frontend.scopes import libm as _libm
from ...frontend.tensor import Tensor
from ...frontend.tile import Rank, Tile
from ...types.numbers.floating import fp


@overload
def atan2[F: fp](y: F, x: F | float) -> F: ...


@overload
def atan2[F: fp, D: Rank, U: Rank](y: Tile[F, D], x: Tile[F, U] | F | float) -> Tile[F]: ...


@overload
def atan2[F: fp, D: Rank, U: Rank](y: Tensor[F, D], x: Tensor[F, U] | F | float) -> Tensor[F]: ...


@overload
def atan2[F: fp](y: float, x: F) -> F: ...


@overload
def atan2[F: fp, D: Rank](y: float, x: Tile[F, D]) -> Tile[F, D]: ...


@overload
def atan2[F: fp, D: Rank](y: float, x: Tensor[F, D]) -> Tensor[F, D]: ...


@_libm
@operation
def atan2[F: fp](
    y: F | float | Tile[F] | Tensor[F],
    x: F | float | Tile[F] | Tensor[F],
) -> F | Tile[F] | Tensor[F]:
    """Angle in radians of the point (x, y), in [-pi, pi]; the signs of y and x pick the quadrant, and a NaN argument
    gives NaN. A signed zero picks the branch, and an infinite argument gives the angle of the limit.

    Accuracy, vendor figures: Apple 6 ulp (Metal Shading Language, table 8.1); NVIDIA 3 ulp (CUDA programming guide,
    mathematical functions). Measured: no sampled ULP bound yet.
    Related: atan, which takes one ratio and so cannot tell opposite quadrants apart.

    """
    intercepted_by_capture("math.atan2")
