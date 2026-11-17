"""Operations and plain functions for the name tests: an operation that a kernel can shadow with a local, a plain
function named like a builtin, and an operation whose printed name nothing lowers."""

from krn import types as T
from krn._internals.operation import declaration, native, operation
from krn.compiler.dtypes import F32
from krn.facts.targets import NV, Apple


@operation
def shadowed(x: T.f32) -> T.f32:
    return x * 6.0


def fma(a: T.f32, b: T.f32, c: T.f32) -> T.f32:
    return a + b


@declaration
def printed_fam[F](x: F) -> F:
    raise NotImplementedError


native(NV, Apple, nvvm={F32: "llvm.fam.f32"}, air={F32: "llvm.fam.f32"})(printed_fam)
