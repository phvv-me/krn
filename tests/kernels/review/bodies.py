"""An operation a sibling module reaches through a relative import, which every target refuses on NVIDIA."""

from krn import types as T
from krn._internals.operation import operation, refuse
from krn.facts.targets import NV


@operation
def refused_op(x: T.f32) -> T.f32:
    return x * 1.5


refuse(refused_op, NV, reason="refused on NVIDIA for the review", instead="call another operation")
