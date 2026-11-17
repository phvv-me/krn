"""The struct and the helper of the struct-import case. `scaled` here and `scaled` in struct_reader share a name and
differ in body, so a capture that resolves helpers by bare name reads the wrong one."""

import krn
from krn import T


@krn.struct
class Scale:
    factor: T.f32


@krn.kernel
def scaled(value: T.f32, factor: T.f32) -> T.f32:
    return value * factor
