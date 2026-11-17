"""Report the coverage of krn in three labeled scopes, and check the coverage configuration for what it hides.

`package` is the run of the tests not marked hardware over `src/krn`, read from coverage.py's JSON report, with its line
and branch percentages stated separately. `excluded` lists every `exclude_lines` pattern of `pyproject.toml` with the
lines it removed, and every `omit` entry with the files it hides. `hardware` is the `krn.hw` gate from its own run,
given with `--hardware`, and it is never added to the package. `--check` exits 1 when the package statements are below
`fail_under`, when `omit` hides a source file, or when an exclusion pattern has no reason in `EXCLUSIONS`. Run
`mb run --env krn krn-coverage` first, then `mb run --env krn python krn/krn.py/src/krn/_internals/coverage/report.py
--check krn/krn.py/coverage.json` from the workspace root.
"""

import ast
import json
import logging
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated

import cyclopts

from krn._internals.dataclass import value

type Json = str | int | float | bool | Sequence[Json] | Mapping[str, Json] | None
type Node = Mapping[str, Json]

ROOT = Path(__file__).resolve().parents[4]
SOURCE = "src/krn"
EXCLUSIONS = {
    "pragma: no cover": "the escape hatch for a line that no run reaches; no statement of src uses it yet",
    "if TYPE_CHECKING:": "the import block that only type checkers read",
    "if __name__ == .__main__.:": "the entry point of a module run as a program rather than imported",
    r"^\s*\.\.\.$": "the body of a Protocol or overload stub, which runs no code",
}
LOG = logging.getLogger(__name__)
APP = cyclopts.App(name="coverage", help=__doc__.splitlines()[0])


@value
class Counts:
    """How many of `total` statements or branches a run covered."""

    covered: int
    total: int

    def __post_init__(self) -> None:
        if not 0 <= self.covered <= self.total:
            raise ValueError(f"covered {self.covered} is outside 0..{self.total}")

    @property
    def percent(self) -> float:
        if self.total == 0:
            raise ValueError("nothing to measure: the scope has no statements or branches")
        return round(100 * self.covered / self.total, 1)


@value
class Scope:
    """One labeled scope of the report, with its statements and its branches kept apart."""

    name: str
    statements: Counts
    branches: Counts

    def line(self) -> str:
        return (
            f"{self.name}: statements {self.statements.percent}% ({self.statements.covered} of "
            f"{self.statements.total}), branches {self.branches.percent}% ({self.branches.covered} of "
            f"{self.branches.total})"
        )


@value
class Config:
    """The `[tool.coverage]` settings of `pyproject.toml` that the checks read."""

    omit: tuple[str, ...]
    exclude_lines: tuple[str, ...]
    fail_under: float


def read_config(pyproject: Path) -> Config:
    coverage = _table(_object(tomllib.loads(pyproject.read_text()), str(pyproject)), "tool", "coverage")
    run, report = _node(coverage, "run"), _node(coverage, "report")
    return Config(
        omit=tuple(_strings(run, "omit")),
        exclude_lines=tuple(_strings(report, "exclude_lines")),
        fail_under=_number(report, "fail_under"),
    )


def read_scope(name: str, report: Node) -> Scope:
    totals = _node(report, "totals")
    return Scope(
        name=name,
        statements=Counts(covered=_int(totals, "covered_lines"), total=_int(totals, "num_statements")),
        branches=Counts(covered=_int(totals, "covered_branches"), total=_int(totals, "num_branches")),
    )


def exclusions(report: Node, patterns: Sequence[str], root: Path) -> dict[str, int]:
    """How many excluded lines each pattern removed: a matching statement counts its lines and the block it opens."""
    removed = dict.fromkeys(patterns, 0)
    for name, file in _nodes(report, "files").items():
        source = (root / name).read_text()
        lines = source.splitlines()
        left = set(_ints(file, "excluded_lines"))
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.stmt):
                continue
            if matched := next((p for p in patterns if re.search(p, lines[node.lineno - 1])), None):
                owned = left & set(range(node.lineno, (node.end_lineno or node.lineno) + 1))
                removed[matched] += len(owned)
                left -= owned
    return removed


def problems(report: Node, config: Config, root: Path) -> list[str]:
    """Every way the configuration or the package statements fall short, one message each; empty when none does."""
    found = [
        f"coverage_report: exclude_lines pattern {pattern!r} has no reason in EXCLUSIONS"
        for pattern in config.exclude_lines
        if pattern not in EXCLUSIONS
    ]
    hidden = _hidden(config.omit, root)
    if hidden:
        shown = ", ".join(hidden[:3]) + (", ..." if len(hidden) > 3 else "")
        found.append(f"coverage_report: omit hides {len(hidden)} files ({shown}); remove it or list it under excluded")
    percent = read_scope("package", report).statements.percent
    if percent < config.fail_under:
        found.append(f"coverage_report: package statements {percent}% is below fail_under {config.fail_under}")
    return found


def _hidden(omit: Sequence[str], root: Path) -> list[str]:
    """The source files that an `omit` pattern names, relative to the root."""
    paths = (path for pattern in omit for path in root.glob(pattern) if path.is_file() and path.suffix == ".py")
    return sorted(
        path.relative_to(root).as_posix() for path in paths if path.relative_to(root).as_posix().startswith(SOURCE)
    )


def _object(value: Json, name: str) -> Node:
    if not isinstance(value, Mapping):
        raise ValueError(f"'{name}' is not a table")
    return value


def _node(node: Node, key: str) -> Node:
    return _object(node.get(key), key)


def _table(node: Node, *keys: str) -> Node:
    for key in keys:
        node = _node(node, key)
    return node


def _nodes(node: Node, key: str) -> dict[str, Node]:
    return {name: _object(value, name) for name, value in _node(node, key).items()}


def _strings(node: Node, key: str) -> list[str]:
    value = node.get(key, [])
    if not isinstance(value, Sequence) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"'{key}' is not a list of patterns")
    return [str(item) for item in value]


def _ints(node: Node, key: str) -> list[int]:
    value = node.get(key, [])
    if not isinstance(value, Sequence):
        raise ValueError(f"'{key}' is not a list of line numbers")
    lines = [item for item in value if isinstance(item, int)]
    if len(lines) != len(value):
        raise ValueError(f"'{key}' is not a list of line numbers")
    return lines


def _int(node: Node, key: str) -> int:
    value = node.get(key)
    if not isinstance(value, int):
        raise ValueError(f"'{key}' is not a count")
    return value


def _number(node: Node, key: str) -> float:
    value = node.get(key)
    if not isinstance(value, float | int):
        raise ValueError(f"'{key}' is not a number")
    return float(value)


@APP.default
def main(
    path: Annotated[Path, cyclopts.Parameter(help="coverage.json of the tests not marked hardware")] = Path(
        "coverage.json"
    ),
    *,
    hardware: Annotated[Path | None, cyclopts.Parameter(help="coverage.json of the krn.hw gate")] = None,
    check: Annotated[
        bool, cyclopts.Parameter(help="exit 1 on a hidden file, an unexplained pattern or a floor miss")
    ] = False,
) -> None:
    """Report the three scopes of the coverage; with `--check`, exit non-zero on what the configuration hides."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    report = _object(json.loads(path.read_text()), str(path))
    config = read_config(ROOT / "pyproject.toml")
    LOG.info(read_scope("package (tests not marked hardware, src/krn)", report).line())
    for pattern, lines in exclusions(report, config.exclude_lines, ROOT).items():
        LOG.info("excluded: %r removes %d lines", pattern, lines)
    for pattern in config.omit:
        LOG.info("excluded: omit %r hides %d files", pattern, len(_hidden((pattern,), ROOT)))
    if hardware is not None:
        gate = _object(json.loads(hardware.read_text()), str(hardware))
        LOG.info(read_scope("hardware (the krn.hw gate, its own run)", gate).line())
    if check:
        found = problems(report, config, ROOT)
        for message in found:
            LOG.error("%s", message)
        if found:
            raise SystemExit(1)


if __name__ == "__main__":
    APP()
