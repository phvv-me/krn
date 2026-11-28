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
    | {Reduction.MAX: ALL, Reduction.MIN: ALL, Reduction.COUNT: ALL}
)
