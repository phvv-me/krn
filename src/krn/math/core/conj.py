from ..._internals.forms import Folded
from ...types import R
from ._base import Tensor, Tile, operation


@Folded
@operation
def conj[X: ℝ](
    x: X | Tile[X] | Tensor[X] | float | int,
) -> X | Tile[X] | Tensor[X] | float | int:
    """The complex conjugate of a real operand, which is the operand itself."""
    return x
