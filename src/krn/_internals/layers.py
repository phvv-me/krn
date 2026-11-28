from abc import ABC, abstractmethod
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


@value
class LibraryIdentity(Identity):
    layer: ClassVar[Layer] = Layer.LIBRARY


class Implementation(ABC):
    """What every layer's implementation shares: a read-only identity that the registry files it under. A subclass
    sets it as a class attribute, so the identity is a constant of the implementation, not state of an instance."""

    @property
    @abstractmethod
    def identity(self) -> Identity: ...
