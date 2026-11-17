"""Write docs/benchmarks/gemm-600.md: GEMM 600 on each machine, from the measurements the lake keeps.

`mb data query` runs sql/gemm600.sql from the workspace root, where its paths resolve, and this module formats its rows.
The shape, tolerance and declared unsupported versions come from the study's common.toml. A cell with no value reads
`not run`, and a failed run never reads as a time.
"""

import json
import logging
import math
import re
import tomllib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Annotated

import cyclopts
from kbench.report.lake import query
from kbench.report.markdown import NOT_RUN, table

from krn._internals.dataclass import value

ROOT = Path(__file__).resolve().parents[4]
WORKSPACE = ROOT.parents[1]
QUERY = Path(__file__).with_name("sql") / "gemm600.sql"
STUDY = WORKSPACE / "research" / "backend-study" / "examples" / "600_dense_write_a_tiled_gemm" / "common.toml"
SCRATCH = ROOT / "tmp" / "report" / "gemm600.csv"
OUT = ROOT / "docs" / "benchmarks" / "gemm-600.md"
MACHINES = ("m4pro", "rtx3090", "rtx4090", "rtx5080")
HEADER = [
    "Version",
    "Status",
    "Median (us)",
    "Fastest to slowest (us)",
    "Cold first call (ms)",
    "Size, kernel",
    "Size, file",
    "Halstead volume / difficulty",
    "Cyclomatic / concepts",
    "Correct (max abs error)",
    "Versions",
]
RIGHT = frozenset(range(2, 9))
NAMED_ERROR = re.compile(r"\b\w*Error\b|error:")
LOG = logging.getLogger(__name__)


@value
class Study:
    """The GEMM 600 definition in the study's common.toml."""

    m: int
    n: int
    k: int
    rtol: float
    atol: float
    unsupported: Mapping[str, str]
    unsupported_on: Mapping[str, Mapping[str, str]]

    def declared(self, machine: str, language: str) -> str:
        """The reason the study declares `language` unsupported on `machine`, or "" when it does not."""
        return self.unsupported_on.get(machine, {}).get(language, "") or self.unsupported.get(language, "")


@value
class Version:
    """One version's row on one machine. A field is None where the lake holds no value for it."""

    machine: str
    device: str
    driver: str
    started: str
    language: str
    reference: bool
    status: str
    note: str
    median_s: float | None
    min_s: float | None
    max_s: float | None
    first_call_s: float | None
    kernel_size: float | None
    file_size: float | None
    halstead_volume: float | None
    halstead_difficulty: float | None
    cyclomatic: int | None
    concepts: int | None
    check: str
    versions: str


def write_gemm600(out: Annotated[Path, cyclopts.Parameter(help="the markdown file to write")] = OUT) -> None:
    """Write the GEMM 600 page from the lake to OUT."""
    study = _study()
    versions = [_version(study, row) for row in query(QUERY, SCRATCH, WORKSPACE)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_document(study, versions))
    LOG.info("wrote %s: %d versions on %d machines", out, len(versions), len({v.machine for v in versions}))


def _study() -> Study:
    config = tomllib.loads(STUDY.read_text())
    table = config["unsupported"]
    return Study(
        m=config["sizes"]["m"],
        n=config["sizes"]["n"],
        k=config["sizes"]["k"],
        rtol=config["tolerance"]["numpy"]["rtol"],
        atol=config["tolerance"]["numpy"]["atol"],
        unsupported={name: reason for name, reason in table.items() if isinstance(reason, str)},
        unsupported_on={name: reason for name, reason in table.items() if isinstance(reason, dict)},
    )


def _version(study: Study, row: Mapping[str, str]) -> Version:
    declared = study.declared(row["machine"], row["language"])
    return Version(
        machine=row["machine"],
        device=row["device"],
        driver=row["driver"],
        started=row["started"][:10],
        language=row["language"],
        reference=row["group"] == "reference",
        status="unsupported" if declared else row["status"],
        note=_note(declared, row["status"], row["error"]),
        median_s=_number(row["median_s"]),
        min_s=_number(row["min_s"]),
        max_s=_number(row["max_s"]),
        first_call_s=_number(row["first_call_s"]),
        kernel_size=_number(row["kernel_size"]),
        file_size=_number(row["file_size"]),
        halstead_volume=_number(row["halstead_volume"]),
        halstead_difficulty=_number(row["halstead_difficulty"]),
        cyclomatic=_integer(row["cyclomatic"]),
        concepts=_integer(row["concepts"]),
        check=_check(row["correct"]),
        versions=_packages(row["versions"]),
    )


def _number(text: str) -> float | None:
    return float(text) if text else None


def _integer(text: str) -> int | None:
    return int(text) if text else None


def _check(text: str) -> str:
    """Whether the output matches the NumPy product within tolerance, and its largest absolute error."""
    reference = json.loads(text or "{}").get("numpy")
    if reference is None:
        return ""
    error = next(iter(reference["max_abs_error"].values()))
    return f"{'yes' if reference['correct'] else 'no'}, {error:.3g}"


def _packages(text: str) -> str:
    return ", ".join(f"{name} {version}" for name, version in json.loads(text or "{}").items())


def _note(declared: str, status: str, error: str) -> str:
    """Why a version has no timing: the study's declared reason, then the named error of a run that failed."""
    if status == "ok":
        return ""
    line = _error_line(error)
    if not declared:
        return line
    return f"{declared} Run: {line}" if status == "failed" and line else declared


def _error_line(error: str) -> str:
    """The line of a failed run that names its error, else its last line."""
    lines = [line.strip() for line in error.splitlines() if line.strip()]
    named = [line for line in lines if NAMED_ERROR.search(line)]
    line = (named or lines or [""])[-1]
    return line if len(line) <= 200 else f"{line[:197]}..."


def _document(study: Study, versions: Sequence[Version]) -> str:
    sections = [_section(machine, [v for v in versions if v.machine == machine]) for machine in MACHINES]
    return "\n\n".join([_intro(study), *sections]) + "\n"


def _intro(study: Study) -> str:
    return "\n".join(
        [
            "# GEMM 600 benchmark",
            "",
            "Generated by `mb run --env krn krn-report` from the study's benchmark JSON kept in the lake; do not edit "
            "it by hand. The shape, tolerance and declared unsupported versions come from the study's `common.toml`.",
            "",
            f"The task is C = A @ B with float16 inputs and float32 accumulation, A {study.m} x {study.k} and "
            f"B {study.k} x {study.n}. The 600 is the example number, not the size. The study's NumPy tolerance is "
            f"rtol {study.rtol:g} and atol {study.atol:g}, and each version is compared with the float32 product "
            "of the same inputs.",
            "",
            "Time is the median of 20 timed calls, with the fastest and slowest of them; the first call is shown "
            "cold. At this shape a call lasts microseconds to milliseconds, so launch overhead likely dominates the "
            "times, and kernel time from the vendor profiler is not recorded yet.",
            "",
            "Size is the geometric mean of the DeepSeek V4.1 and Kimi K3.1 token counts of the minimized source, for "
            "the kernel and for the whole file. Halstead volume and difficulty, cyclomatic complexity and concepts are "
            "measured on the kernel. They come from the source, so they are the same on every machine.",
            "",
            "Only the canonical file of each machine and version is read; sync-conflict copies are not.",
        ]
    )


def _section(machine: str, rows: Sequence[Version]) -> str:
    rows = sorted(rows, key=_order)
    device = _most(v.device for v in rows)
    driver = _most(v.driver for v in rows)
    dates = sorted({v.started for v in rows})
    lines = [
        f"## {device} ({machine})",
        "",
        f"Driver: {driver or NOT_RUN}. Measured {', '.join(dates) or NOT_RUN}.",
        "",
        *table(HEADER, RIGHT, [_row(v) for v in rows]),
    ]
    notes = [f"- **{v.language}**: {v.status}. {v.note}" for v in rows if v.note]
    if notes:
        lines += ["", "Versions without a timing:", "", *notes]
    return "\n".join(lines)


def _order(v: Version) -> tuple[bool, float, str]:
    return (v.status != "ok", math.inf if v.median_s is None else v.median_s, v.language)


def _most(values: Iterable[str]) -> str:
    counts = Counter(item for item in values if item)
    return counts.most_common(1)[0][0] if counts else ""


def _row(v: Version) -> list[str]:
    name = f"{v.language} (reference)" if v.reference else v.language
    return [
        name,
        v.status,
        _scaled(v.median_s, 1e6, "{:,.1f}"),
        _span(v.min_s, v.max_s),
        _scaled(v.first_call_s, 1e3, "{:,.2f}"),
        _scaled(v.kernel_size, 1, "{:.1f}"),
        _scaled(v.file_size, 1, "{:.1f}"),
        _pair(v.halstead_volume, v.halstead_difficulty, "{:,.0f} / {:.1f}"),
        _pair(v.cyclomatic, v.concepts, "{} / {}"),
        v.check or NOT_RUN,
        v.versions or NOT_RUN,
    ]


def _scaled(number: float | None, scale: float, template: str) -> str:
    return NOT_RUN if number is None else template.format(number * scale)


def _span(low: float | None, high: float | None) -> str:
    return NOT_RUN if low is None or high is None else f"{low * 1e6:,.1f} to {high * 1e6:,.1f}"


def _pair(first: float | int | None, second: float | int | None, template: str) -> str:
    return NOT_RUN if first is None or second is None else template.format(first, second)
