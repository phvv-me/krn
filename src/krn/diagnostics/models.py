from typing import Literal

from krn._internals.dataclass import value

type Vendor = Literal["nv", "amd", "apple", "intel"]
type Severity = Literal["note", "warning", "error"]
type Fact = int | float


@value
class Diagnostic:
    id: str
    severity: Severity
    message: str
    suggested_fix: str
    targets: tuple[Vendor, ...]
