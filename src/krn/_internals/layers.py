from .dataclass import value


@value
class Identity:
    """Who an implementation is: its name, the vendor it serves and its version.

    Each layer has a subclass, and dataclass equality compares the class, so one layer's never equals another's."""

    name: str
    vendor: str
    version: str

    def __post_init__(self) -> None:
        if not (self.name and self.vendor and self.version):
            raise ValueError(f"{type(self).__name__} needs a name, a vendor and a version, got {self!r}")


@value
class CompilerIdentity(Identity):
    """The compiler that built an artifact."""


@value
class RuntimeIdentity(Identity):
    """The runtime that launches an artifact."""
