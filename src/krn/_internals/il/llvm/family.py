from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from ....compiler.dtypes import Dtype
from ....errors import Span
from .function import Function
from .operand import Operand


class Family(ABC):
    """Prints the named primitives of one family into one function.

    names: the primitives it prints, each whole or up to its first dot."""

    names: ClassVar[frozenset[str]]

    @abstractmethod
    def value(self, name: str, dtype: Dtype, operands: Sequence[Operand], span: Span | None) -> str:
        """The text of the value of `name`, of type `dtype`, over the scalar `operands`."""

    def __init__(self, function: Function) -> None:
        self.function = function
