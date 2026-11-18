"""Half precision forms: which calls of `krn.math` a half precision operand may make.

A float function of `krn.math` called with an `f16` or a `bf16` operand lowers where a row was written for that type on
the target: the device's own half function, a native instruction that takes every float type, or a row of krn that
answers on the grid of the type (`math/half_rows.py`, `math/bit_rows.py`, `math/half_directed.py`,
`math/half_fused.py`). A function of one value with no such row reads the table of every code of the type, built when
the kernel is captured (`compiler/half_tables.py`): the elementary functions, the activations, and the modes of the
root and of the reciprocal. A half has no other form. krn does not run a body written for the wider floats in half
precision, where it loses digits or leaves the type, and it does not compute in a wider type for its caller (owner,
2026-11-18: "Half precision bodies in general, let it fail or error"). Such a call is a compile error that names the
conversion to write. A complex value of 2 halves, a `c32`, follows the same rule by its rows.

`polyval` and `chebval` are written out as the arithmetic of the calling kernel, so they are arithmetic and not a call.
`krn.fast` and the group operations are not asked.
"""

from types import FunctionType

from ..compiler.dtypes import C32, C64, F32, HALF, Dtype
from ..types.numbers.floating import FloatingPoint
from . import operation, operation_source

# written out at the call as the arithmetic of the calling body, so they have no form of their own to ask about
ARITHMETIC = ("krn.math.polyval", "krn.math.chebval")


def wider_of(key: operation.Key, dtype: Dtype) -> Dtype | None:
    """The type a half precision operand of `dtype` converts to before the call `key`, which has no form in `dtype` on
    its target; None where the call has one, or is no float function's."""
    table, function, family = key.table, key.function, type(key.target)
    strict = table.numerics is not operation.Numerics.FAST and table.collective is None
    if not strict or function in map(operation_source.named_function, ARITHMETIC):
        return None
    if dtype == C32:
        own = operation.names_type(function, C32, family)
        return C64 if not own and operation.names_type(function, C64, family) else None
    if dtype not in HALF or not _is_float_function(function):
        return None
    return None if operation.has_row_for(function, dtype, family) else F32


def _is_float_function(function: FunctionType) -> bool:
    """Whether a function is about floats alone: a float class bounds one of its type parameters."""
    bounds = (getattr(parameter, "__bound__", None) for parameter in function.__type_params__)
    return any(isinstance(bound, type) and issubclass(bound, FloatingPoint) for bound in bounds)
