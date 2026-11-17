"""Operations and the registered bodies the integration tests expand: a refusal inside an expansion, a recursion, and a
late registration that reaches a launched kernel. The callers that reach them from another module are in
`operation_callers`."""

from krn import math
from krn import types as T
from krn._internals.operation import operation


@operation
def bad_body(x: T.f32) -> T.f32:
    return math.popc(x)  # a refusal raised inside the expansion: a float has no population count


@operation
def loop(x: T.f32) -> T.f32:
    return loop(x)  # a registered body that calls itself


@operation
def scale(x: T.f32) -> T.f32:
    return x * 2.0


def scaled_ten(x: T.f32) -> T.f32:
    return x * 10.0
