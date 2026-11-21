from ..._internals.forms import Analytic
from ..._internals.operation import operation
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...types import R


@Analytic
@operation
def square[X: ℝ](x: X | Tile[X] | Tensor[X]) -> X | Tile[X] | Tensor[X]:
    """x * x in the operand's type: an integer wraps as its multiply does, and a float rounds once."""
    return x * x
