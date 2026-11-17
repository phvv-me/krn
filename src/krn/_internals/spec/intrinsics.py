"""The coverage matrix of the device intrinsics: every catalog entry, its route on NVIDIA and on Apple, and the reason
for each refusal, rendered as the table of `docs/intrinsics.md`. The rows come from `krn.facts.catalog` only, so the
table and the catalog cannot disagree; `missing` names any entry the text lacks a row for.
"""

from collections.abc import Iterable
from pathlib import Path

from krn.facts.catalog import ENTRIES, Entry

ROOT = Path(__file__).resolve().parents[4]  # the krn.py repository
DOC = ROOT / "docs" / "intrinsics.md"
VENDORS = (("nv", "NVIDIA"), ("apple", "Apple"))


def route(entry: Entry, vendor: str) -> str:
    """How `entry` runs on `vendor`: native, composed as a software sequence, or refused with its reason."""
    if vendor not in entry.lowered:
        reason = entry.note or f"no {vendor} lowering of this row"
        return f"refused: {reason}"
    if vendor in entry.composed:
        return "composed"
    if vendor == "nv" and entry.sm:
        return f"native from sm_{entry.sm}"
    return "native"


def reached(entry: Entry) -> str:
    """The public function that reaches the row, or why none does. A family this table does not map says so, and never
    claims a function it has not checked."""
    name = entry.name
    if name.startswith("simd."):
        return "not reached: krn.simd and krn.math lower these lanes lane by lane on NVIDIA until the spelling lands"
    if name.startswith("atomic_block."):
        return f"`atomic.{name.removeprefix('atomic_block.')}` on block-shared memory"
    if name.startswith("atomic_system."):
        return f"`atomic.{name.removeprefix('atomic_system.')}` with system scope (refused by name on shared memory)"
    if name == "warp.sync":
        return "`warp.sync`, and the groups that wait on it (`cg.Tile.sync`)"
    if name.startswith("thread.fence_"):
        return f"`krn.{name}`"
    return "not mapped"


def cell(text: str) -> str:
    return text.replace("|", "\\|")


def render(entries: Iterable[Entry] = ENTRIES) -> str:
    """The markdown of the matrix: one row per entry, sorted by name."""
    lines = [
        "# Device intrinsics: coverage matrix",
        "",
        "Generated from `krn.facts.catalog` by `krn._internals.spec.intrinsics`; do not edit by hand. A route is "
        "native when the target has one instruction for the row, composed when a software sequence stands in, and "
        "refused with its reason when the target has no lowering. The refusal is what a call raises at capture. "
        "`Reached by` names the public function that reaches the row; `not reached` says none does, and `not mapped` "
        "says this table has no record of one.",
        "",
        "| Intrinsic | What it does | " + " | ".join(label for _, label in VENDORS) + " | Reached by |",
        "|---|---|" + "---|" * len(VENDORS) + "---|",
    ]
    for entry in sorted(entries, key=lambda item: item.name):
        routes = [cell(route(entry, vendor)) for vendor, _ in VENDORS]
        lines.append(
            f"| `{entry.name}` | {cell(entry.summary)} | " + " | ".join(routes) + f" | {cell(reached(entry))} |"
        )
    return "\n".join(lines) + "\n"


def missing(entries: Iterable[Entry], text: str) -> list[str]:
    """The names of the entries that have no row in `text`."""
    return [entry.name for entry in entries if f"| `{entry.name}` |" not in text]


def write(path: Path = DOC) -> None:
    path.write_text(render())


if __name__ == "__main__":
    write()
