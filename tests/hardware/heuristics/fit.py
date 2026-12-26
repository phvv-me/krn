"""Fit the routes of the library's bodies to the rows `routes.py` timed and write `src/krn/hw/route_table.py`.

`python fit.py <rows.json> ...`. A body's seconds are modeled as `floor + least / share`, `least` being the call's work
at the device's peak rates. Each measured architecture gets its own rows, and its family (`sm`, `apple`) the rows
fitted over all of its architectures. The log scores the table for each architecture and function: how often it names
the fastest body, and the mean and worst ratio of the named body's seconds to the fastest's."""

import json
import logging
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from math import exp, inf, log
from pathlib import Path

import numpy as np
from timed import Timed

from krn.hw.routes import rows as table_rows
from krn.ops.attention.call import attended
from krn.ops.constants import OWN
from krn.ops.convolution.call import convolved
from krn.ops.graph import executed
from krn.ops.product.multiplied import multiplied
from krn.ops.product.stacks import stacked
from krn.ops.tensor_reduce import along
from krn.ops.tensor_scan import scanned

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("fit")

type Routes = dict[tuple[str, str], dict[str, tuple[float, float]]]
type Table = dict[str, Routes]

GENERALS = {
    "along": along,
    "attended": attended,
    "convolved": convolved,
    "executed": executed,
    "matmul": multiplied,
    "scanned": scanned,
    "stacked": stacked,
}

TABLE = Path(__file__).parents[3] / "src/krn/hw/route_table.py"
FEWEST = 2
CONTESTED = 2
HIT = 1.05
MISSED = 1.5
MICRO = 1e6
FLOORS = 80
SHARES = np.logspace(-4, 1, 500)
HEADER = '''\
"""The measured routes `krn.hw.routes` reads, written by `tests/hardware/heuristics/fit.py` from the sweep's rows and
never by hand: architecture or family, then (function, type), then label, giving (floor seconds, share of peak)."""

from collections.abc import Mapping

MEASURED: Mapping[str, Mapping[tuple[str, str], Mapping[str, tuple[float, float]]]] = {
'''


def timed(paths: Iterable[Path]) -> list[Timed]:
    """The rows of `paths` a body ran; a later file's row of a cell and body replaces an earlier one."""
    rows = (
        Timed(
            arch=row["target"],
            function=row["function"],
            dtype=row["dtype"],
            label=row["label"],
            shape=tuple(row["shape"]),
            work=row["least"] * row["idle"],
            seconds=row["seconds"],
        )
        for path in paths
        for row in json.loads(path.read_text())
        if row["seconds"] and row["least"]
    )
    return list({(*row.cell, row.label): row for row in rows}.values())


def route(rows: Sequence[Timed]) -> tuple[float, float]:
    """The floor and share of a grid with the least mean squared log ratio of modeled to measured seconds."""
    work, seconds = (np.array([getattr(row, name) for row in rows]) for name in ("work", "seconds"))
    floors = np.concatenate(([0.0], np.geomspace(1e-7, max(seconds.min(), 2e-7), FLOORS)))
    modeled = floors[:, None, None] + work[None, None, :] / SHARES[None, :, None]
    error = (np.log(modeled / seconds) ** 2).mean(axis=2)
    floor, share = np.unravel_index(error.argmin(), error.shape)
    return float(f"{floors[floor]:.3g}"), float(f"{SHARES[share]:.3g}")


def routes(rows: Iterable[Timed]) -> Routes:
    """The route of each body of each (function, type) that ran `FEWEST` cells or more."""
    groups: defaultdict[tuple[str, str, str], list[Timed]] = defaultdict(list)
    for row in rows:
        groups[row.function, row.dtype, row.label].append(row)
    fitted: Routes = defaultdict(dict)
    for (function, dtype, label), group in sorted(groups.items()):
        if len(group) >= FEWEST:
            fitted[function, dtype][label] = route(group)
    return dict(fitted)


def table(rows: Sequence[Timed]) -> Table:
    """Each architecture's routes, and each family's over all of its architectures."""
    keys = sorted({row.arch for row in rows} | {row.family for row in rows})
    return {key: routes(row for row in rows if key in (row.arch, row.family)) for key in keys}


def written(fitted: Table) -> str:
    """The table as the module `krn.hw.route_table`, in the formatter's own layout."""
    lines = [HEADER.rstrip("\n")]
    for key, groups in fitted.items():
        lines.append(f'    "{key}": {{')
        for (function, dtype), bodies in groups.items():
            entries = [f'"{label}": ({floor!r}, {share!r})' for label, (floor, share) in bodies.items()]
            head = f'        ("{function}", "{dtype}"): {{'
            if len(one := f"{head}{', '.join(entries)}}},") <= 120:
                lines.append(one)
            else:
                lines += [head, *(f"            {entry}," for entry in entries), "        },"]
        lines.append("    },")
    return "\n".join([*lines, "}", ""])


@dataclass(slots=True)
class Worth:
    """The ratios, over one architecture's cells of a function, of the body each order names to the fastest body."""

    named: list[float] = field(default_factory=list)
    own: list[float] = field(default_factory=list)
    vendor: list[float] = field(default_factory=list)
    unseen: list[float] = field(default_factory=list)

    def line(self, arch: str, function: str) -> str:
        hits = sum(ratio < HIT for ratio in self.named) / len(self.named)
        return (
            f"{arch:10} {function:20} cells {len(self.named):3}  fastest named {hits:4.0%}  "
            f"table {self.mean(self.named):5.2f} (worst {max(self.named):5.2f})  own {self.mean(self.own):5.2f}  "
            f"vendor first {self.mean(self.vendor):5.2f}  unseen {self.mean(self.unseen):5.2f}"
        )

    @staticmethod
    def mean(ratios: Sequence[float]) -> float:
        return exp(sum(log(ratio) for ratio in ratios) / len(ratios)) if ratios else float("nan")

    def score(self, bodies: Mapping[str, Timed], taken: Callable[[Table], Timed], fitted: Table, others: Table) -> None:
        """Add one cell: the bodies that ran it, and the one `taken` names from a table.

        The orders are `fitted`'s, the vendor's body first (no table), krn's own always, and `others`, the family's
        rows fitted without this architecture."""
        fastest, chosen = min(bodies.values(), key=lambda row: row.seconds), taken(fitted)
        self.named.append(chosen.seconds / fastest.seconds)
        self.vendor.append(taken({}).seconds / fastest.seconds)
        self.own += [bodies[OWN].seconds / fastest.seconds] if OWN in bodies else []
        self.unseen += [taken(others).seconds / fastest.seconds] if any(others.values()) else []
        if chosen.seconds >= MISSED * fastest.seconds:
            took, least = (f"{row.label} {row.seconds * MICRO:.1f} us" for row in (chosen, fastest))
            logger.info("missed %s %s %s %s: %s, %s", *chosen.cell, took, least)


def named(bodies: Mapping[str, Timed], fitted: Table, arch: str, function: str, dtype: str) -> Timed:
    """The row of the body `fitted` names on `arch`, by least modeled seconds, then registration order."""
    general = GENERALS[function.partition("_")[0]]
    order = [general.labels[body] for _, body in general.nodes]
    known = table_rows(fitted, arch, function, dtype)

    def place(label: str) -> tuple[int, float]:
        if label in known:
            floor, share = known[label]
            return 0, floor + bodies[label].work / share
        return 1, inf if label == OWN else order.index(label) if label in order else len(order)

    return bodies[min(bodies, key=place)]


def worth(rows: Sequence[Timed], fitted: Table) -> dict[tuple[str, str], Worth]:
    """The worth of `fitted` by architecture and function, over cells `CONTESTED` bodies or more ran."""
    cells: defaultdict[tuple[str, str, str, tuple[int, ...]], dict[str, Timed]] = defaultdict(dict)
    for row in rows:
        cells[row.cell][row.label] = row
    others: dict[str, Table] = {
        arch: {family: routes(row for row in rows if row.family == family and row.arch != arch)}
        for arch, family in {(row.arch, row.family) for row in rows}
    }
    found: defaultdict[tuple[str, str], Worth] = defaultdict(Worth)
    for (arch, function, dtype, _), bodies in cells.items():
        if len(bodies) >= CONTESTED:
            found[arch, function].score(
                bodies, partial(named, bodies, arch=arch, function=function, dtype=dtype), fitted, others[arch]
            )
    return found


def main(paths: Sequence[Path]) -> None:
    rows = timed(paths)
    if lacking := [name for name in GENERALS if not any(row.function.startswith(name) for row in rows)]:
        raise SystemExit(f"the rows hold no cell of {lacking}: name an older sweep's rows of them before these")
    fitted = table(rows)
    TABLE.write_text(written(fitted))
    logger.info("%d rows of %d files: wrote %s", len(rows), len(paths), TABLE)
    for (arch, function), kept in sorted(worth(rows, fitted).items()):
        logger.info(kept.line(arch, function))


main([Path(each) for each in sys.argv[1:]])
