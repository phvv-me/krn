import json
import sys
from dataclasses import dataclass, field

from .device_safe import Reason, device_safe


def importable(cls: type) -> bool:
    """Whether cls is found again under its module and qualified name, so a rebuild or another process can find it."""
    found = sys.modules.get(cls.__module__)
    for part in cls.__qualname__.split("."):
        found = getattr(found, part, None)
    return found is cls


@dataclass(repr=False)
class ErrorClassTable:
    """The exception classes a kernel raises, numbered in the order they were registered: a record holds the number."""

    classes: list[type[BaseException]] = field(default_factory=list)

    def __hash__(self) -> int:
        """Hashed by its classes: a registration changes the value, so hash a table once its kernel is captured."""
        return hash(tuple(self.classes))

    def register(self, cls: type[BaseException]) -> int:
        """The id of cls, which a new class gets here."""
        if cls not in self.classes:
            self.classes.append(cls)
        return self.classes.index(cls)

    def cls_of(self, identifier: int) -> type[BaseException]:
        """The class registered under identifier."""
        return self.classes[identifier]

    def device_reason(self, cls: type[BaseException]) -> Reason | None:
        """Why cls cannot be raised on a device; None when it can."""
        return device_safe(cls)

    def matches(self, raised_id: int, handler: type[BaseException]) -> bool:
        """Whether an error of class raised_id is caught by `except handler`, as issubclass decides."""
        return issubclass(self.classes[raised_id], handler)

    def dumps(self) -> str:
        """The qualified names in id order, as JSON. Every class must be importable by its name."""
        for cls in self.classes:
            if not importable(cls):
                raise ValueError(f"{cls.__qualname__} is not importable by name, so another process cannot find it")
        return json.dumps([[cls.__module__, cls.__qualname__] for cls in self.classes])
