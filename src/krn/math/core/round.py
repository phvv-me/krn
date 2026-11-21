import builtins

from ..._internals.forms import Wholed
from ..._internals.operation import Services, compose, native, operation, same_as
from ...compiler.dtypes import F16, PY_FLOAT
from ...compiler.ir import Const, Expr, Fn, Math
from ...errors import Span
from ...facts.targets import Apple, Target
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...types.numbers.scalar import Scalar
from ._lanes import _lanes
from ._operand_sets import FLOATS, Shape


def _round_float(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """Round to the nearest integer, ties to even, keeping the float type. A Python float is folded as Python rounds."""
    (x,) = operands
    if isinstance(x, Const) and x.dtype == PY_FLOAT:
        return Const(PY_FLOAT, float(builtins.round(x.value)), span=span)
    return Math(_lanes(x.dtype, shape), Fn.ROUND, (x,), span=span)


@Wholed
@native(Apple, air={F16: "libm.rint"})
@compose(_round_float, Target, operands=FLOATS | {PY_FLOAT})
@operation
def round[X: Scalar](
    x: X | Tile[X] | Tensor[X],
) -> X | Tile[X] | Tensor[X]:
    """Round half to even, as Python's `round` does, keeping a float's type; an integer is already whole.

    With a mode, `round(x, T.rd)` is `floor`, `T.ru` is `ceil`, `T.rz` is `trunc`, and `T.ra` is `round_away`."""
    return x


same_as(builtins.round, round)
