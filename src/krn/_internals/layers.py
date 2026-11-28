from enum import StrEnum, auto
from typing import TYPE_CHECKING, ClassVar

from .dataclass import value

if TYPE_CHECKING:
    pass


class Layer(StrEnum):
    COMPILER = auto()
    RUNTIME = auto()
    LIBRARY = auto()


@value
class Identity:
    """Who an implementation is: its name, the vendor it serves and its version. Each layer has a subclass that
    binds `layer`, and dataclass equality compares the class, so an identity of one layer never equals another."""

    layer: ClassVar[Layer]
    name: str
    vendor: str
    version: str

    def __post_init__(self) -> None:
        if not (self.name and self.vendor and self.version):
            raise ValueError(f"{type(self).__name__} needs a name, a vendor and a version, got {self!r}")


@value
class CompilerIdentity(Identity):
    layer: ClassVar[Layer] = Layer.COMPILER


@value
class RuntimeIdentity(Identity):
    layer: ClassVar[Layer] = Layer.RUNTIME
