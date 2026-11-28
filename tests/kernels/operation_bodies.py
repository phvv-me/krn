from krn import math
from krn import types as T
from krn._internals.operation import operation


@operation
def bad_body(x: T.f32) -> T.f32:
    return math.popc(x)


@operation
def loop(x: T.f32) -> T.f32:
    return loop(x)


@operation
def scale(x: T.f32) -> T.f32:
    return x * 2.0


def scaled_ten(x: T.f32) -> T.f32:
    return x * 10.0
