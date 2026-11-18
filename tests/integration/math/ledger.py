"""The recorded state of the math table: what each cell gave on the targets it was measured on.

`bounds.json` is generated from the records of `measure` and is never written by hand. For a cell it holds the
library the reference came from, the bound of its error in units of the last place (twice the largest error measured
on any recorded target, and at least 2), the route the compiler named on each target, and the refusal of each target
that refuses it, and the key of the cell on each target, which says whether the cell has changed since it was recorded
(`Cell.key`). A value that every recorded target shares is stored once, under `*`. A cell whose measurement is
not credible (a result of another kind than the reference's, or an error past 64 units) has no bound: it is held
as disputed, with the numbers that say why, until its operands or its reference get an entry. A cell that
`accepted.py` names is the exception: its error is a known limit of the function, so it keeps a bound of twice
that error, with the reason and the count of results of another kind it was recorded with.
"""

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from .accepted import reason

PATH = Path(__file__).with_name("bounds.json")
EVERY = "*"  # the key of a value that every recorded target shares
CREDIBLE = 64.0  # the largest error, in units of the last place, that a measurement may show and still be a bound


ROUTES = (
    ("computed in f32", "through f32"),
    ("no native instruction", "composed"),
)  # a phrase of the compiler's note, then the route it names


def route_of(notes: str) -> str:
    """What the compiler said of a cell's route, in a few words; empty for a route it does not remark on."""
    return ", ".join(route for phrase, route in ROUTES if phrase in notes)


def _shared(by_target: Mapping[str, str], targets: Iterable[str]) -> dict[str, str]:
    """A value a target, with one `*` entry where every recorded target has the same value."""
    values = set(by_target.values())
    if len(values) == 1 and set(by_target) == set(targets):
        return {EVERY: values.pop()}
    return dict(by_target)


@dataclass(frozen=True)
class Entry:
    """One cell: a function in one number type."""

    reference: str = ""  # the library of the reference, empty where no library has the function
    finer: bool = False  # the reference is finer than float64
    bound: float = 0.0  # the largest error allowed, in units of the last place
    # the bound is of the conditioned error: against the larger of one unit of the result and what half a unit of
    # each operand moves it by, which is the scale next to a zero of the function
    conditioned: bool = False
    routes: dict[str, str] = field(default_factory=dict)  # target, then what the compiler said of the route
    refused: dict[str, str] = field(default_factory=dict)  # target, then the compiler's reason
    unmeasured: str = ""  # why a lowered cell has no error
    accepted: str = ""  # why the cell keeps an error past what a bound may be (`accepted.ACCEPTED`)
    wrong: int = 0  # the results of another kind than the reference's that an accepted cell was recorded with
    keys: dict[str, str] = field(default_factory=dict)  # target, then the key of the cell on it (`Cell.key`)

    def refusal(self, target: str) -> str | None:
        """The reason `target` refuses the cell, or None where it lowers it or was never recorded."""
        return self.refused.get(target, self.refused.get(EVERY))

    def route(self, target: str) -> str | None:
        return self.routes.get(target, self.routes.get(EVERY))

    def key(self, target: str) -> str:
        """The key the cell had on `target` when it was recorded, or "" where no key was."""
        return self.keys.get(target, "")


@dataclass(frozen=True)
class Ledger:
    """Every cell with its entry, and the targets the entries were measured on."""

    targets: tuple[str, ...]
    cells: dict[str, dict[str, Entry]]

    @classmethod
    def load(cls, path: Path = PATH) -> Self:
        stored = json.loads(path.read_text())
        cells = {
            function: {label: Entry(**entry) for label, entry in by_type.items()}
            for function, by_type in stored["cells"].items()
        }
        return cls(tuple(stored["targets"]), cells)

    @classmethod
    def built(cls, records: Iterable[Mapping[str, str | float | int | bool]]) -> Self:
        """The ledger of a set of records, each a line `measure` wrote; a function with no cell is left out."""
        grouped: dict[tuple[str, str], list[Mapping[str, str | float | int | bool]]] = {}
        targets: dict[str, None] = {}
        for record in records:
            targets[str(record["target"])] = None
            if record["type"]:
                grouped.setdefault((str(record["function"]), str(record["type"])), []).append(record)
        cells: dict[str, dict[str, Entry]] = {}
        for (function, label), rows in grouped.items():
            cells.setdefault(function, {})[label] = cls._entry(rows, tuple(targets))
        return cls(tuple(targets), cells)

    @staticmethod
    def _entry(rows: list[Mapping[str, str | float | int | bool]], targets: tuple[str, ...]) -> Entry:
        refused = {str(row["target"]): str(row["reason"]) for row in rows if row["status"] == "refused"}
        lowered = [row for row in rows if row["status"] != "refused"]
        measured = [row for row in lowered if row["status"] == "measured"]
        routes = {str(row["target"]): str(row["route"]) for row in lowered}
        lowering = [target for target in targets if target not in refused]
        unmeasured = next((str(row["reason"]) for row in lowered if row["status"] != "measured"), "")
        plain = max((float(row["worst"]) for row in measured), default=0.0)
        eased = [float(row.get("conditioned", 0.0)) for row in measured if float(row["worst"]) > CREDIBLE]
        conditioned = bool(eased) and all(0.0 < value <= CREDIBLE for value in eased)
        within = [float(row["worst"]) for row in measured if float(row["worst"]) <= CREDIBLE]
        worst = max([*eased, *within], default=0.0) if conditioned else plain
        wrong = max((int(row["wrong"]) for row in measured), default=0)
        known = reason(str(rows[0]["function"]), str(rows[0]["type"])) if measured else ""
        if measured and (wrong or worst > CREDIBLE) and not known:
            unmeasured = (
                f"disputed: {wrong} results of another kind than the reference's and a largest error of {worst:.3g} "
                "units, so the operands or the reference of this function need an entry before it has a bound"
            )
        credible = bool(measured) and not unmeasured
        return Entry(
            reference=str(measured[0]["reference"]) if credible else "",
            finer=bool(measured[0]["finer"]) if credible else False,
            bound=float(max(2, math.ceil(2 * worst))) if credible else 0.0,
            conditioned=conditioned and credible,
            routes=_shared(routes, lowering) if credible else {},
            refused=_shared(refused, targets),
            unmeasured=unmeasured,
            accepted=known if credible and (wrong or worst > CREDIBLE) else "",
            wrong=wrong if credible and known else 0,
            keys={str(row["target"]): str(row["key"]) for row in rows if row.get("key")},
        )

    def key(self, function: str, label: str, target: str) -> str:
        """The key the ledger holds for a cell on a target, or "" where it holds none."""
        entry = self.cells.get(function, {}).get(label)
        return "" if entry is None else entry.key(target)

    def write(self, path: Path = PATH) -> None:
        cells = {
            function: {
                label: {key: value for key, value in vars(entry).items() if value} for label, entry in by_type.items()
            }
            for function, by_type in sorted(self.cells.items())
        }
        path.write_text(
            json.dumps({"targets": list(self.targets), "cells": cells}, indent=1, ensure_ascii=False) + "\n"
        )
