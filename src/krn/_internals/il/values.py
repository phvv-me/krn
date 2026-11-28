"""Values of the IL: each is defined once, has a type, and may remember the Python name it came from.

Equality is by fields (`id`, `type`, `name`), so a function rebuilt with the same numbering compares equal, which is
what the text round trip checks. `Ids` hands out the numbers of one kernel.
"""

from enum import StrEnum, auto

from ..dataclass import node
from .types import Type


class ProvenanceKind(StrEnum):
    LITERAL = auto()  # written in the source
    # An int argument or struct field that reaches a constant place (a range step, a tile extent, a capacity, an
    # allocation shape) and is never stored: keyed by value in the specialization, and gone from the entry signature.
    # An unstored argument that reaches no constant place stays a runtime parameter, or every value would recompile.
    ARGUMENT = auto()
    DERIVED = auto()  # computed from other constants
    TARGET = auto()  # a fact of the target: group_width, shared_bytes, matrix_unit


@node
class Provenance:
    """Why a value is constant (W3). `detail` is the argument's name, the derivation as text (`tile / threads`) or the
    target fact's name; a literal has none. An `argument` constant is only an argument that reaches a constant place
    (see `ProvenanceKind.ARGUMENT`), never every argument that happens to be unstored."""

    kind: ProvenanceKind
    detail: str = ""

    @classmethod
    def literal(cls) -> Provenance:
        return cls(ProvenanceKind.LITERAL)

    @classmethod
    def argument(cls, name: str) -> Provenance:
        return cls(ProvenanceKind.ARGUMENT, name)

    @classmethod
    def derived(cls, expression: str) -> Provenance:
        return cls(ProvenanceKind.DERIVED, expression)

    @classmethod
    def target(cls, fact: str) -> Provenance:
        return cls(ProvenanceKind.TARGET, fact)

    def __str__(self) -> str:
        return f"{self.kind}: {self.detail}" if self.detail else str(self.kind)


@node
class Value:
    """A single-assignment value. `id` is unique in its kernel; `name` is a hint for the text, never an identity."""

    id: int
    type: Type
    name: str | None = None

    def __str__(self) -> str:
        return f"%{self.name or self.id}"


type ConstValue = bool | int | float | str  # a str is a StrEnum member of a `FactType` constant


class Ids:
    """The counter that numbers the values of one kernel."""

    def __init__(self, start: int = 0) -> None:
        self._next = start

    def next(self) -> int:
        number = self._next
        self._next += 1
        return number

    def value(self, type_: Type, name: str | None = None) -> Value:
        return Value(self.next(), type_, name)
