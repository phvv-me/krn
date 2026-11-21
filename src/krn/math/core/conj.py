from ..._internals.forms import Folded
from ..._internals.operation import operation
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...types import R


@Folded
@operation
def conj[X: ℝ](
    x: X | Tile[X] | Tensor[X] | float | int,
) -> X | Tile[X] | Tensor[X] | float | int:
    """The complex conjugate of a real operand, which is the operand itself."""
    return x
