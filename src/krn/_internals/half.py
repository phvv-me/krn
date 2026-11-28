from types import FunctionType

from ..compiler.dtypes import C32, C64, F32, HALF, Dtype
from ..types.numbers.floating import FloatingPoint
from . import operation, operation_source

ARITHMETIC = ("krn.math.polyval", "krn.math.chebval")


def wider_of(key: operation.Key, dtype: Dtype) -> Dtype | None:
    """The type the refusal of the call `key` names for a half precision operand of `dtype`, which has no row in
    `dtype` on its target; None where the call has one, or is no float function's."""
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
