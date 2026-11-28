"""The printed form of a value: its LLVM text and type, and the vector helpers that build and split such values."""

from ....compiler.dtypes import Dtype
from ...dataclass import node
from .function import SsaFunction


@node
class Operand:
    """A value as the printer holds it: its LLVM text and type, the dtype of its element when it has one (a scalar's
    own, a vector's or a pointer's pointee), and the address space number when it is a pointer."""

    text: str
    type: str
    element: Dtype | None = None
    space: int | None = None

    @property
    def dtype(self) -> Dtype:
        """The element dtype of a value that has one: every operand of a scalar operation, a load or a store does."""
        if self.element is None:
            raise TypeError(f"the operand {self.text} of type {self.type} has no element dtype")
        return self.element

    @property
    def is_vector(self) -> bool:
        return self.type.startswith("<")

    @property
    def is_pointer(self) -> bool:
        return self.space is not None

    @property
    def pair(self) -> tuple[str, str]:
        """The (type, text) pair that `Function.invoke` takes."""
        return self.type, self.text


def build(function: SsaFunction, element: str, values: tuple[str, ...]) -> str:
    """The vector of `values`, each an operand of type `element`."""
    shape, built = f"<{len(values)} x {element}>", "undef"
    for index, value in enumerate(values):
        built = function.compute(f"insertelement {shape} {built}, {element} {value}, i32 {index}")
    return built


def lanes(function: SsaFunction, operand: Operand) -> tuple[str, ...]:
    """The elements of a vector operand as operands of its element type; a scalar is its own single element."""
    if not operand.is_vector:
        return (operand.text,)
    count = int(operand.type.removeprefix("<").partition(" x ")[0])
    return tuple(function.compute(f"extractelement {operand.type} {operand.text}, i32 {i}") for i in range(count))


def element_of(vector_type: str) -> str:
    """The LLVM element type of the vector type `<n x T>`."""
    return vector_type.removeprefix("<").removesuffix(">").partition(" x ")[2]
