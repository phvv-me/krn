"""Build and check the conformance table of the site: one row per target, counting the subjects that ran.

`build --from <run>` reads one materialized run of the conformance suite and writes `conformance.json` to `--out`,
keeping only the rows that pass `check`. A subject is applicable when it ran, so `applicable` is
`pass + partial + fail`; a skip has its own column and is not in the percentage. `percent` is
`round(100 * pass / applicable, 1)`. `check <file>` exits 1 and names each row or cell that does not add up. Run it
from the workspace root with `mb run --env krn python krn/krn.py/src/krn/_internals/conformance/build.py check <file>`.
"""

import json
import logging
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated

import cyclopts

from krn._internals.dataclass import value

type Json = str | int | float | bool | Sequence[Json] | Mapping[str, Json] | None
type Node = Mapping[str, Json]

TARGETS = {
    "mac/c": "Mac, C",
    "mac/metal": "Mac, Metal",
    "silo/c": "silo, C",
    "silo/cuda": "RTX 5080, CUDA",
    "crimson/c": "crimson, C",
    "crimson/cuda": "RTX 3090, CUDA",
    "gh200/c": "GH200 Grace, C",
    "gh200/cuda": "GH200 H100, CUDA",
}
LOG = logging.getLogger(__name__)
APP = cyclopts.App(name="conformance", help=__doc__.splitlines()[0])


@value
class Row:
    """One target's subjects: `passed`, `partial` and `failed` ran, `skipped` did not, with the two percentages."""

    target: str
    label: str
    applicable: int
    passed: int
    partial: int
    failed: int
    skipped: int
    percent: float
    kernels_of_all: float

    def __post_init__(self) -> None:
        if self.applicable == 0:
            raise ValueError(f"row '{self.target}' has no applicable subject")
        total = self.passed + self.partial + self.failed
        if self.applicable != total:
            raise ValueError(
                f"row '{self.target}': {self.passed}+{self.partial}+{self.failed} = {total} "
                f"!= applicable {self.applicable}"
            )
        if self.percent != _percent(self.passed, self.applicable):
            raise ValueError(f"row '{self.target}': percent {self.percent} != {_percent(self.passed, self.applicable)}")

    @classmethod
    def from_entry(cls, entry: Node) -> Row:
        """The row a written entry holds; a missing count is named, never defaulted."""
        return cls(
            target=str(entry.get("target", "")),
            label=str(entry.get("label", "")),
            applicable=_count(entry, "applicable"),
            passed=_count(entry, "pass"),
            partial=_count(entry, "partial"),
            failed=_count(entry, "fail"),
            skipped=_count(entry, "skip"),
            percent=_number(entry, "percent"),
            kernels_of_all=_number(entry, "kernels_of_all"),
        )

    def to_json(self) -> dict[str, Json]:
        return {
            "target": self.target,
            "label": self.label,
            "applicable": self.applicable,
            "pass": self.passed,
            "partial": self.partial,
            "fail": self.failed,
            "skip": self.skipped,
            "percent": self.percent,
            "kernels_of_all": self.kernels_of_all,
        }


@value
class Cell:
    """One family's subjects on one row: the ones that ran, the ones that passed, and the skips."""

    target: str
    family: str
    applicable: int
    passed: int
    skipped: int
    percent: float | None

    def to_json(self) -> dict[str, Json]:
        return {
            "target": self.target,
            "family": self.family,
            "applicable": self.applicable,
            "pass": self.passed,
            "skip": self.skipped,
            "percent": self.percent,
        }


@value
class Table:
    """The published conformance table of one run: its date, the families, the rows that check and their cells."""

    date: str
    families: tuple[str, ...]
    rows: tuple[Row, ...]
    cells: tuple[Cell, ...]

    def to_json(self) -> dict[str, Json]:
        return {
            "date": self.date,
            "rows": [row.to_json() for row in self.rows],
            "families": list(self.families),
            "cells": [cell.to_json() for cell in self.cells],
        }


def build_document(run: Node) -> Table:
    """The table of one run: each target's row when it passes `Row`, and the cells of the rows that do."""
    counts, by_family = _tally(run)
    summary = _object(run.get("summary"))
    families = _strings(run, "families")
    rows: list[Row] = []
    cells: list[Cell] = []
    for target, label in TARGETS.items():
        tally = counts[target]
        passed, partial, failed = tally["pass"], tally["partial"], tally["fail"]
        applicable = passed + partial + failed
        try:
            row = Row(
                target=target,
                label=label,
                applicable=applicable,
                passed=passed,
                partial=partial,
                failed=failed,
                skipped=tally["skip"],
                percent=_percent(passed, applicable) if applicable else 0.0,
                kernels_of_all=_number(_object(_object(summary.get(target)).get("kernels")), "percent_of_all"),
            )
        except ValueError as error:
            LOG.error("dropped: %s", error)
            continue
        rows.append(row)
        cells.extend(_cell(label, family, by_family.get((target, family))) for family in families)
    return Table(date=str(run.get("date", "")), families=tuple(families), rows=tuple(rows), cells=tuple(cells))


def problems_of(document: Node) -> list[str]:
    """Every row and cell of a written table that does not add up, one message each; empty when all of them do."""
    problems: list[str] = []
    rows: list[Row] = []
    for entry in _objects(document, "rows"):
        try:
            rows.append(Row.from_entry(entry))
        except ValueError as error:
            problems.append(str(error))
    cells = _objects(document, "cells")
    for row in rows:
        own = [cell for cell in cells if cell.get("target") == row.label]
        try:
            applicable = sum(_count(cell, "applicable", "cell") for cell in own)
            passed = sum(_count(cell, "pass", "cell") for cell in own)
            skipped = sum(_count(cell, "skip", "cell") for cell in own)
        except ValueError as error:
            problems.append(str(error))
            continue
        if (applicable, passed, skipped) != (row.applicable, row.passed, row.skipped):
            problems.append(
                f"row '{row.target}': its cells add to {passed} pass of {applicable}, {skipped} skip; the row says "
                f"{row.passed} pass of {row.applicable}, {row.skipped} skip"
            )
    return problems


def _tally(run: Node) -> tuple[dict[str, Counter[str]], dict[tuple[str, str], Counter[str]]]:
    """How many subjects of each target are in each state, over all families and per family."""
    counts: dict[str, Counter[str]] = {target: Counter() for target in TARGETS}
    by_family: dict[tuple[str, str], Counter[str]] = {}
    for subject in _objects(run, "subjects"):
        family = _text(subject, "family")
        cells = _object(subject.get("cells"))
        for target in TARGETS:
            if target not in cells:
                continue
            state = _text(_object(cells[target]), "state")
            counts[target][state] += 1
            by_family.setdefault((target, family), Counter())[state] += 1
    return counts, by_family


def _cell(label: str, family: str, tally: Counter[str] | None) -> Cell:
    """One family's cell of a row; a family nothing ran in has no percentage."""
    tally = tally or Counter()
    applicable = tally["pass"] + tally["partial"] + tally["fail"]
    passed = tally["pass"]
    return Cell(
        target=label,
        family=family,
        applicable=applicable,
        passed=passed,
        skipped=tally["skip"],
        percent=_percent(passed, applicable) if applicable else None,
    )


def _percent(passed: int, applicable: int) -> float:
    """The public pass rate: passing subjects over the subjects that ran."""
    return round(100 * passed / applicable, 1)


def _object(value: Json) -> Node:
    if not isinstance(value, Mapping):
        raise ValueError(f"expected an object, got {value!r}")
    return value


def _objects(node: Node, key: str) -> list[Node]:
    value = node.get(key)
    if not isinstance(value, Sequence) or isinstance(value, str):
        raise ValueError(f"'{key}' is not a list")
    return [_object(item) for item in value]


def _strings(node: Node, key: str) -> list[str]:
    value = node.get(key)
    if not isinstance(value, Sequence) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"'{key}' is not a list of names")
    return [str(item) for item in value]


def _text(node: Node, key: str) -> str:
    value = node.get(key)
    if not isinstance(value, str):
        raise ValueError(f"'{key}' is not text in {node!r}")
    return value


def _count(entry: Node, key: str, noun: str = "row") -> int:
    value = entry.get(key)
    if not isinstance(value, int):
        raise ValueError(f"{noun} '{entry.get('target', '')}' has no {key} count")
    return value


def _number(entry: Node, key: str) -> float:
    value = entry.get(key)
    if not isinstance(value, float | int):
        raise ValueError(f"row '{entry.get('target', '')}' has no {key} value")
    return float(value)


@APP.command
def check(path: Annotated[Path, cyclopts.Parameter(help="conformance.json to validate")]) -> None:
    """Exit 1, naming each row and cell that does not add up."""
    problems = problems_of(_object(json.loads(path.read_text())))
    for problem in problems:
        LOG.error("%s: %s", path, problem)
    if problems:
        raise SystemExit(1)
    LOG.info("%s: every row adds up", path)


@APP.command
def build(
    source: Annotated[Path, cyclopts.Parameter(name="--from", help="one materialized run of the conformance suite")],
    *,
    out: Annotated[Path, cyclopts.Parameter(help="directory of conformance.json")],
) -> None:
    """Write `conformance.json` from one run, keeping only the rows that pass `check`."""
    table = build_document(_object(json.loads(source.read_text())))
    document = table.to_json()
    problems = problems_of(document)
    if problems:
        for problem in problems:
            LOG.error("%s", problem)
        raise SystemExit(1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "conformance.json").write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    LOG.info("wrote %s with %d rows", out / "conformance.json", len(table.rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    APP()
