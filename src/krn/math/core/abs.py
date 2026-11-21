import builtins

from ..._internals.forms import Modulus
from ..._internals.operation import Services, compose, native, operation, same_as
from ...compiler.dtypes import F16, PY_FLOAT, Dtype, Kind
from ...compiler.ir import Const, Expr, Fn, Math
from ...errors import Span
from ...facts.targets import Apple, Target
from ...frontend.tensor import Tensor
from ...frontend.tile import Tile
from ...types import R
from ._identity import _identity
from ._lanes import _lanes
from ._operand_sets import FLOATS, SIGNED, UNSIGNED, Shape
from ._select_negative import _select_negative
from .where import where


def _absolute_float(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """A float's magnitude is the IR's absolute value, which clears the sign bit; a constant is folded."""
    (x,) = operands
    if isinstance(x, Const):
        return Const(x.dtype, builtins.abs(x.value), span=span)
    return Math(_lanes(x.dtype, shape), Fn.ABS, (x,), span=span)


def _absolute_signed(lower: Services, operands: tuple[Expr, ...], shape: Shape, span: Span) -> Expr:
    """A signed integer's magnitude: the negation where it is negative. A negation wraps (rule 12), so the minimum of
    its type is its own magnitude; `checked_abs` raises for it instead. A constant folds to the wrapped value."""
    (x,) = operands
    if isinstance(x, Const):
        value = builtins.abs(x.value)
        return Const(x.type, _wrap_signed(x.dtype, int(value)) if x.dtype.kind is Kind.SINT else value, span=span)
    return _select_negative(lower, x, span, lambda negation: negation)


def _wrap_signed(dtype: Dtype, value: int) -> int:
    """`value` reduced to the signed range of `dtype` by two's complement, as the wrapping negation does."""
    modulus = 1 << dtype.bits
    return (value + modulus // 2) % modulus - modulus // 2


@Modulus
@native(Apple, air={F16: "libm.abs"})
@compose(_absolute_float, Target, operands=FLOATS | {PY_FLOAT})
@compose(_absolute_signed, Target, operands=SIGNED)
@compose(_identity, Target, operands=UNSIGNED)
@operation
def abs[X: ℝ](
    x: X | Tile[X] | Tensor[X] | float | int,
) -> X | Tile[X] | Tensor[X] | float | int:
    """Absolute value: a float clears its sign bit, and a signed integer negates when it is negative, so the minimum
    of its type raises. Python's `abs` is this operation."""
    return where(x < 0, -x, x)


same_as(builtins.abs, abs)
