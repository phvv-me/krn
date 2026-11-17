from ..dataclass import value
from .kinds import InstallKind


@value
class Installation:
    """One measured installation.

    closure: identity of the pinned dependency closure it was installed from, such as its lock digest.
    downloaded_bytes: size of the artifacts that closure downloads.
    installed_bytes: size of the files the installation leaves on disk.
    fresh_import_s: wall time of a new interpreter that imports krn and exits.
    first_result_s: wall time of a new interpreter with an empty cache through its first synchronized result,
        which includes cold compilation.
    """

    name: str
    kind: InstallKind
    closure: str
    downloaded_bytes: int
    installed_bytes: int
    fresh_import_s: float
    first_result_s: float

    def __post_init__(self) -> None:
        measured = {
            "downloaded_bytes": self.downloaded_bytes,
            "installed_bytes": self.installed_bytes,
            "fresh_import_s": self.fresh_import_s,
            "first_result_s": self.first_result_s,
        }
        negative = [field for field, amount in measured.items() if amount < 0]
        if negative:
            raise ValueError(f"{self.name} has negative {', '.join(negative)}")
