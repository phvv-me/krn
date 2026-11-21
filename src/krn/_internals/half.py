"""Half precision forms: how a call of `krn.math` with a half precision operand lowers.

A float function called with an `f16` or a `bf16` operand takes the row its function declares for the type on the
target, in the function's own file: the device's own half function (Metal's), the definition of the vendor's header
(NVIDIA's `cuda_fp16.hpp` and `cuda_bf16.hpp`, `_internals/nvvm/nv_half.py`), or a form of krn on the bits of the type
(`math/half_rows.py`, `bit_rows.py`, `half_directed.py`, `half_fused.py`, `half_length.py`, and the integer `exp` and
`log` of `math/core`). A function with no such row computes in `f32` and rounds once to the type, with a warning
when the kernel is compiled (`Builder.narrow_call`): owner, 2026-11-18, "compile errors make no sense" and a type
the hardware lacks is emulated with a warning. `wider_of` says which calls those are.

A complex value of 2 halves, a `c32`, lowers by its rows alone. `polyval` and `chebval` are written out as the
arithmetic of the calling kernel, so they are arithmetic and not a call. `krn.fast` and the group operations are
not asked.
"""

from types import FunctionType

from ..compiler.dtypes import C32, C64, F32, HALF, Dtype
from ..types.numbers.floating import FloatingPoint
from . import operation, operation_source

# written out at the call as the arithmetic of the calling body, so they have no form of their own to ask about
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
