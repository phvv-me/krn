import krn
from krn import T


@krn.struct
class Scale:
    factor: T.f32


@krn.kernel
def scaled(value: T.f32, factor: T.f32) -> T.f32:
    return value * factor
