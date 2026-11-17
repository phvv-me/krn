"""The invariances each operation keeps. An operation claims a flag when its bits stay equal under that change of the
same logical inputs. An operation whose order is routine-defined, or whose result a library may change, claims none,
so a request it cannot keep is refused. Operations absent from the registry claim none.

Layout promise: an elementwise operation and a reduction ordered by logical index (max and min here) keep their bits
under any layout of the same logical values. A sum or a mean, whose order a routine may choose, is not promised. A
transposed or strided view is not admitted yet, so the tensor constructors raise `UnsupportedViewError` for it.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from .contract import Invariance
from .ir import Fn, Op, Reduction

ALL: Final = Invariance.BATCH | Invariance.LAYOUT | Invariance.TILING | Invariance.PARTITION | Invariance.SOFTWARE
NONE: Final = Invariance(0)
_EXACT_FUNCTIONS = (
    Fn.ABS,
    Fn.CEIL,
    Fn.FLOOR,
    Fn.FMA,
    Fn.MAXIMUM,
    Fn.MINIMUM,
    Fn.ROUND,
    Fn.SQRT,
    Fn.TRUNC,
)
INVARIANT: Final[Mapping[Op | Fn | Reduction, Invariance]] = MappingProxyType(
    {op: ALL for op in Op}
    | {fn: ALL for fn in _EXACT_FUNCTIONS}
    | {Reduction.MAX: ALL, Reduction.MIN: ALL, Reduction.COUNT: ALL}  # an integer count is exact in any order
)
