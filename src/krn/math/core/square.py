from ..._internals.forms import Analytic
from ...types import R
from ._base import Tensor, Tile, operation


@Analytic
@operation
def square[X: ℝ](x: X | Tile[X] | Tensor[X]) -> X | Tile[X] | Tensor[X]:
    """x * x in the operand's type: an integer wraps as its multiply does, and a float rounds once."""
    return x * x
