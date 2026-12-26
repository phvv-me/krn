from .._internals.operation import (
    Builder,
    Services,
    compose,
    declaration,
    missing,
)
from ..compiler.dtypes import INTEGERS, U32, Dtype
from ..compiler.ir import Expr, Intrinsic
from ..errors import CaptureError, Span
from ..facts.targets import Target
from ..types.numbers.integer import Integer, u32, u64
from ..types.numbers.scalar import Scalar
from .declarations import intercepted_by_capture
from .memory import Vector

type Mask = u64


def _bits(name: str, result: Dtype | None) -> Builder:
    """A bit function over one integer scalar: the intrinsic of its name, typed as the result or as the operand."""

    def lowered(_: Services, operands: tuple[Expr, ...], shape: tuple[int, ...] | None, span: Span) -> Expr:
        if shape is not None:
            raise CaptureError(span, f"`{name}` takes a scalar integer: index the tile element and call per element")
        (x,) = operands
        return Intrinsic(result or x.type, name, (x,), span=span)

    return lowered


class Dim3:
    """A launch count along x, y and z, non-negative and below 2**31."""

    x: int
    y: int
    z: int


@compose(_bits("popcount", U32), Target, operands=INTEGERS)
@missing(instead="popc takes an integer: convert the operand with .to(...) to a fixed-width integer type")
@declaration
def popc(x: Integer) -> u32:
    """The number of bits set."""
    intercepted_by_capture("popc")


@compose(_bits("reverse_bits", None), Target, operands=INTEGERS)
@missing(instead="brev takes an integer: convert the operand with .to(...) to a fixed-width integer type")
@declaration
def brev[T: Integer](x: T) -> T:
    """The bit pattern read backwards: 0b10110110 becomes 0b01101101 in 8 bits."""
    intercepted_by_capture("brev")


@compose(_bits("leading_zeros", U32), Target, operands=INTEGERS)
@missing(instead="clz takes an integer: convert the operand with .to(...) to a fixed-width integer type")
@declaration
def clz(x: Integer) -> u32:
    """The number of zero bits above the highest set bit; the width of the type for 0."""
    intercepted_by_capture("clz")


@compose(_bits("first_set", U32), Target, operands=INTEGERS)
@missing(instead="ffs takes an integer: convert the operand with .to(...) to a fixed-width integer type")
@declaration
def ffs(x: Integer) -> u32:
    """The position of the lowest set bit counting from 1, and 0 for 0."""
    intercepted_by_capture("ffs")


def shared_array[T: Scalar](dtype: type[T], size: int) -> Vector[T]:
    """Block-shared memory, sized at compile time. Every thread of the block sees the same array. The call is an
    allocation that capture declares by name, so it has no operation row."""
    raise NotImplementedError("shared_array is a kernel construct: call it inside a @kernel function")
