"""One language across the examples and the hardware lines: each of its records with its figures and the size of its
example's version, and its result on each hardware line."""

from ...languages import Kind
from ..markdown import NOT_RUN, table
from ..model import Benchmarks, Hardware, Measurement
from .common import header, link, variant_of
from .hardware import marks, record_cells
from .headline import Figures, Row, cell_of, cell_text, row_of, size_text

COLUMNS = [
    "Example",
    "Hardware",
    "Size class",
    "Median (ms)",
    "SM clock (median MHz)",
    "Temperature (median °C)",
    "Throttle reasons",
    "Spread (p10 to p90, rcv, drift)",
    "GB/s (checked rows only)",
    "% of speed of light (checked rows only, dtype peak)",
    "Status",
    "Speedup over reference (checked rows only)",
    "Lines",
    "Tokens DeepSeek V4.1",
    "Tokens Kimi K3.1",
    "Size vs krn",
    "Measured (UTC)",
    "File",
]
NUMERIC = {3, 4, 5, 8, 12, 13, 14}
RESULT_COLUMNS = ["Hardware", "Result on the line"]


def language_page(bench: Benchmarks, language: str, figures: Figures) -> str:
    row = row_of(bench, language, figures)
    lead = [
        f"{_kind(row)}, {variant_of(language)}. Gold on: {row.gold}.",
        _size_lead(row),
        "The reference route is torch eager on a GPU and NumPy on a CPU; each record's speedup is taken against it "
        "at the same size class. Lines and tokens are those of the example's version of this language, the same on "
        "every hardware line.",
        "Layers: [headline](../index.md), [compatibility](../compatibility.md), [raw records](../records.md).",
    ]
    results = [[hw.label, cell_text(cell_of(bench, hw, language, figures), hw.slug, "../")] for hw in bench.hardware]
    lines = {(hw.host, hw.ran_on): hw for hw in bench.hardware}
    body = [
        _record_row(bench, lines[version.host, version.line], language, version)
        for version in bench.measurements
        if version.language == language
    ]
    out = header(language, lead)
    out += ["## Result on each hardware line", "", *table(RESULT_COLUMNS, set(), results), ""]
    out += ["## Records", "", *table(COLUMNS, NUMERIC, body), ""]
    return "\n".join(out) + "\n"


def _kind(row: Row) -> str:
    return "Library reference" if row.kind is Kind.LIBRARY else "Kernel language"


def _size_lead(row: Row) -> str:
    return (
        f"Size, geomean over {row.counted} examples: lines {_number(row.lines)}, tokens DeepSeek V4.1 "
        f"{_number(row.deepseek)} and Kimi K3.1 {_number(row.kimi)}; size against krn: {size_text(row)}."
    )


def _number(value: float | None) -> str:
    return NOT_RUN if value is None else f"{value:,.1f}"


def _record_row(bench: Benchmarks, hw: Hardware, language: str, version: Measurement) -> list[str]:
    count = bench.count(version.example, language)
    library = bench.kinds[language] is Kind.LIBRARY
    size, median, clock, temperature, throttle, spread, gbs, sol, status, speedup, measured, stem = record_cells(
        bench, hw, version
    )
    return [
        link(version.example, f"../examples/{version.example}.md") + marks(bench, version),
        hw.label,
        size,
        median,
        clock,
        temperature,
        throttle,
        spread,
        gbs,
        sol,
        status,
        speedup,
        _tokens(None if count is None else count.lines_implementation, library),
        _tokens(None if count is None else count.deepseek_implementation, library),
        _tokens(None if count is None else count.kimi_implementation, library),
        _ratio(bench, version.example, language, library),
        measured,
        stem,
    ]


def _tokens(number: float | None, library: bool) -> str:
    if number is None:
        return NOT_RUN
    return f"({number:,.0f})" if library else f"{number:,.0f}"


def _ratio(bench: Benchmarks, example: str, language: str, library: bool) -> str:
    if library:
        return "not compared (reference)"
    ratio = bench.size_ratio(example, language)
    return NOT_RUN if ratio is None else f"{ratio:.2f}"
