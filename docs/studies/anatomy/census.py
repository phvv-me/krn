"""The hot loop of each kernel an anatomy session kept, counted an element (anatomy.md, tool 6).

krn's machine code then reads beside every other language's at the same cell. Runs on any machine over the kept
listings:

    mb run --env krn python docs/studies/anatomy/census.py table <anatomy folder>... --out <file.md>
    mb run --env krn python docs/studies/anatomy/census.py show <file.sass>

A kernel's loops are its backward branches, and a trip is the heaviest path through a loop's body: the one with the
most global bytes under no predicate (then the most global bytes, then the fewest global accesses, then the most
instructions), since a main body runs unmasked where its masked tail does not, and a vector path runs where its
scalar fallback, which moves the same bytes, does not (`sass_trip.Weight`). A kernel's phases are the heaviest trips
of its innermost loops that load and that store global memory, one when one loop does both; a kernel with no such
loop is one path from its entry to an exit by the same rule. An element is a trip's global bytes loaded (else
stored) over the element type's size, and each phase's counts go over its own elements. Counts are static, one trip's
worth, and two static rules can pick a path that does not run: a vector access ptxas predicates on the uniform test
that chose it loses to a scalar fallback guarded by branches, and a fast path unrolled into an outer loop loses to the
fallback loop nested inside it. Executed counts an instruction (anatomy.md, tool 3) settle both."""

import json
import logging
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from cyclopts import App
from sass_listing import Listing
from sass_table import INSTRUCTION, Instruction, instructions
from sass_trip import ROLES, Trip

ELEMENT_BYTES = {"bfloat16": 2, "float16": 2, "float64": 8, "float32": 4}
SLOW_PATHS = ("FCHK", "CALL")
KERNELS_SHOWN = 3
NANOSECONDS_A_MICROSECOND = 1000
PAIRED = ("instructions", "address", "float", "special", "load_width", "store_width")
VERSUS_HEADER = (
    "| cell | leader | leader us | krn us | ratio | instr | address | float | special | load bytes | store bytes "
    "| krn slow paths | krn memory opcodes |"
)
CELL_HEADER = (
    "| language | kernel | min us | regs | block | counted | elements a trip | instr | memory | address | float "
    "| special | exchange | control | predicated | slow | memory opcodes |"
)
app = App(help="The hot loop of each kept kernel, counted an element.")
logging.basicConfig(level=logging.INFO, format="%(message)s")
type Row = dict[str, str | int | float | bool | None]


@dataclass(frozen=True)
class Census:
    """One kernel row of an anatomy session with its phases' trips.

    `trusted` is false where the listing kept beside the row may be another kernel's of the same name: captures
    before the plugin keyed kernels by their resources."""

    folder: str
    dtype: str
    row: dict[str, str | int | float]
    trips: tuple[Trip, ...]
    trusted: bool

    def elements(self, trip: Trip) -> float | None:
        """The elements a thread handles a trip of `trip`, by the global bytes it loads, else stores."""
        moved = trip.moved("global load") or trip.moved("global store")
        return moved / ELEMENT_BYTES[self.dtype] if moved else None

    def record(self) -> Row:
        """The census as one flat row, each phase's counts over its own elements and summed."""
        shares = [(trip, self.elements(trip) or 1.0) for trip in self.trips]
        body = tuple(each for trip in self.trips for each in trip.body)
        memory = sum((trip.memory for trip in self.trips), Counter())
        return {
            "folder": self.folder,
            "dtype": self.dtype,
            "language": self.row["language"],
            "kernel": self.row["kernel"],
            "min_us": int(self.row["min_ns"]) / NANOSECONDS_A_MICROSECOND,
            "launches": self.row["launches"],
            "registers": self.row["registers"],
            "grid": self.row["grid"],
            "block": self.row["block"],
            "trusted": self.trusted,
            "looped": all(trip.closed for trip in self.trips),
            "elements_a_trip": "/".join(f"{self.elements(trip) or 0:g}" for trip in self.trips),
            "instructions": sum(len(trip.body) / elements for trip, elements in shares),
            **{role: sum(trip.roles[role] / elements for trip, elements in shares) for role in ROLES},
            "load_bytes": sum(trip.moved("global load") for trip in self.trips),
            "store_bytes": sum(trip.moved("global store") for trip in self.trips),
            "load_width": _mean_width(body, "global load"),
            "store_width": _mean_width(body, "global store"),
            "shared_bytes": sum(trip.moved("shared load") + trip.moved("shared store") for trip in self.trips),
            "predicated": sum(each.predicated for each in body) / len(body) if body else 0.0,
            "slow_paths": sum(each.base in SLOW_PATHS for each in body),
            "memory_opcodes": " ".join(f"{op}x{count}" for op, count in sorted(memory.items())),
        }


def _mean_width(body: Sequence[Instruction], kind: str) -> float | None:
    """The mean bytes an instruction of `kind` in `body` moves a thread, None where there is none."""
    widths = [each.width for each in body if each.kind == kind]
    return sum(widths) / len(widths) if widths else None


def _censuses(folder: Path) -> Iterator[Census]:
    """Each kernel row of the anatomy folder `folder` with its phases."""
    owners: dict[str, tuple[int, int, int]] = {}
    for line in (folder / "kernels.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["nodeid"] == "<between tests>" or not row["sass"]:
            continue
        resources = (row["registers"], row["static_shared"], row["local"])
        owner = owners.setdefault(row["kernel"], resources)
        trusted = row["candidates"] >= 1 if "candidates" in row else owner == resources
        params = row["nodeid"].rpartition("[")[2]
        dtype = next((name for name in ("bfloat16", "float16", "float64") if f"-{name}-" in params), "float32")
        listing = Listing(tuple(instructions((folder / "sass" / row["sass"]).read_text())))
        if listing.body:
            yield Census(folder.name, dtype, row, listing.phases(), trusted)


def _languages(rows: Sequence[Row]) -> dict[str, list[Row]]:
    """Each language's rows of one cell, slowest kernel first.

    The languages go by their kernels' summed time, least first."""
    grouped: dict[str, list[Row]] = {}
    for row in sorted(rows, key=lambda row: -float(row["min_us"] or 0)):
        grouped.setdefault(str(row["language"]), []).append(row)
    return dict(sorted(grouped.items(), key=lambda pair: sum(float(row["min_us"] or 0) for row in pair[1])))


def _cell_lines(rows: Sequence[Row]) -> list[str]:
    """The markdown rows of one cell: each language's slowest kernels, the fastest language first."""
    return [
        "| "
        + " | ".join(
            [
                language,
                str(row["kernel"])[:48].replace("|", "/"),
                f"{row['min_us']:.1f}",
                str(row["registers"]),
                str(row["block"]),
                "loop" if row["looped"] else "whole",
                str(row["elements_a_trip"]),
                f"{row['instructions']:.1f}",
                *(f"{row[key]:.1f}" for key in ROLES),
                f"{100 * float(row['predicated'] or 0):.0f}%",
                str(row["slow_paths"]),
                str(row["memory_opcodes"])[:60] + ("" if row["trusted"] else " (listing may be another's)"),
            ]
        )
        + " |"
        for language, kernels in _languages(rows).items()
        for row in kernels[:KERNELS_SHOWN]
    ]


def _versus_line(cell: str, languages: Mapping[str, list[Row]]) -> str | None:
    """krn's slowest kernel beside the leader's as one markdown row.

    Each pair of counts reads as krn's / the leader's. The leader is the language other than krn whose kernels'
    summed device time is least; None without either."""
    totals = {language: sum(float(row["min_us"] or 0) for row in kernels) for language, kernels in languages.items()}
    mine = next((language for language in languages if language.startswith("krn")), None)
    leader = next((language for language in languages if not language.startswith("krn")), None)
    if mine is None or leader is None:
        return None
    ours, theirs = languages[mine][0], languages[leader][0]
    return (
        "| "
        + " | ".join(
            [
                cell,
                leader,
                f"{totals[leader]:.1f}",
                f"{totals[mine]:.1f}",
                f"{totals[mine] / totals[leader]:.2f}",
                *(f"{float(ours[key] or 0):.1f} / {float(theirs[key] or 0):.1f}" for key in PAIRED),
                str(ours["slow_paths"]),
                str(ours["memory_opcodes"])[:50] + ("" if ours["trusted"] else " (listing may be another's)"),
            ]
        )
        + " |"
    )


@app.command
def table(*folders: Path, out: Path) -> None:
    """Write the census of the anatomy `folders` as markdown tables and its rows as JSON lines.

    folders: anatomy folders, each holding `kernels.jsonl` and `sass/`.
    out: the markdown file; its `.jsonl` sibling takes the rows.
    """
    rows = [census.record() for folder in folders for census in _censuses(folder)]
    out.with_suffix(".jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    cells: dict[str, list[Row]] = {}
    for row in rows:
        cells.setdefault(f"{row['folder']} {row['dtype']}", []).append(row)
    versus = [line for cell, members in sorted(cells.items()) if (line := _versus_line(cell, _languages(members)))]
    lines = [
        "Counts are an element of each phase's hot trip (a thread's instructions along it over the elements it",
        "loads, else stores), summed over a staged kernel's load and store phases.",
        "",
        "## krn beside the leader",
        "",
        VERSUS_HEADER,
        "|" + " --- |" * 13,
        *versus,
        "",
    ]
    for cell, members in sorted(cells.items()):
        lines += [f"## {cell}", "", CELL_HEADER, "|" + " --- |" * 17, *_cell_lines(members), ""]
    out.write_text("\n".join(lines))
    logging.info("%d kernels in %d cells to %s", len(rows), len(cells), out)


@app.command
def show(sass: Path) -> None:
    """Log each loop of one kept listing with its heaviest trip, then the phases' own lines.

    sass: a `.sass` file an anatomy session kept.
    """
    text = sass.read_text()
    listing = Listing(tuple(instructions(text)))
    phases = listing.phases()
    for first, last in listing.loops():
        trip = listing.trip(first, last)
        logging.info(
            "loop %#06x..%#06x: trip of %d instructions, %d global bytes (%d unguarded), %s%s",
            first,
            last,
            len(trip.body),
            trip.weight[1],
            trip.weight[0],
            dict(trip.roles),
            "  <- phase" if trip in phases else "",
        )
    addresses = {each.address for trip in phases for each in trip.body}
    for line in text.splitlines():
        if (match := INSTRUCTION.search(line)) and int(match.group(1), 16) in addresses:
            logging.info("%s", match.group(0))


if __name__ == "__main__":
    app()
