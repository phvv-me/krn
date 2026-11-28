"""The target facts and the maturity table the compatibility matrix reads as data, never by import: `krn-report-targets`
exports the facts of krn's target tables to a JSON file, and the maturity table is read from krn's docs/maturity.md."""

import json
from pathlib import Path

from .._values import value

MATURITY_HEADER = "| Family | Level | Evidence | Pending or not executed | Supported cases and refusals |"


@value
class Target:
    """One architecture of the target facts: its vendor, warp and shared memory, the features it has, and the element
    formats it stores and multiplies natively."""

    arch: str
    vendor: str
    warp_size: int
    shared_bytes: int
    features: frozenset[str]
    storage: frozenset[str]
    mma: frozenset[str]


@value
class Family:
    """One feature family of the maturity table: its level for the release, its evidence, and what is pending."""

    family: str
    level: str
    evidence: str
    pending: str


def load_targets(path: Path) -> list[Target]:
    """The targets of the exported facts file, in registry order."""
    return [
        Target(
            arch=str(row["arch"]),
            vendor=str(row["vendor"]),
            warp_size=int(row["warp_size"]),
            shared_bytes=int(row["shared_bytes"]),
            features=frozenset(row["features"]),
            storage=frozenset(row["storage"]),
            mma=frozenset(row["mma"]),
        )
        for row in json.loads(path.read_text())
    ]


def load_maturity(path: Path) -> list[Family]:
    """The families of the maturity table: the rows under its header, up to the first line that is not a table row."""
    lines = path.read_text().splitlines()
    rows = lines[lines.index(MATURITY_HEADER) + 2 :]
    families = []
    for line in rows:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split(" | ")]
        families.append(Family(family=cells[0], level=cells[1], evidence=cells[2], pending=cells[3]))
    return families
