"""The surface of os-signpost that krn uses, checked against the package's shipped cy.pyx."""

from collections.abc import Callable
from enum import Enum

class Signposter:
    class Category(Enum):
        PointsOfInterest = "PointsOfInterest"
        DynamicTracing = "DynamicTracing"
        DynamicStackTracing = "DynamicStackTracing"

    def __init__(self, subsystem: str, category: Category | str) -> None: ...
    def begin_interval(self, msg: str) -> Callable[[str | None], None]: ...
