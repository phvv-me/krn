"""The raw records: one row per cell with its record id, its file, its time and the census count of its version, as a
CSV beside a page that summarizes them and names every record whose source changed after it was measured."""

import csv
import dataclasses
import io
import json
from collections import Counter
from collections.abc import Sequence

from ..markdown import table
from ..model import Benchmarks, Measurement, line_slug, size_of
from .common import header, left_out, link, span

CENSUS_FIELDS = (
    "census_measured_at",
    "census_source_sha256",
    "census_tokens_implementation",
    "census_deepseek_implementation",
    "census_kimi_implementation",
    "census_lines_implementation",
)
STATUSES = ("correct", "loose", "timed", "failed", "unsupported", "skipped", "timeout")
LEAD = (
    "One row per cell: the latest record of each (machine, example, size class, language). A record id is the file it "
    "came from, its example, its size class and its language, joined by slashes. The census columns repeat the count "
    "of the version file as it stands, which is the count every table uses; `source_changed` marks a cell whose record "
    "was measured on a source the file no longer has."
)


def record_id(m: Measurement) -> str:
    return f"{line_slug(m.host, m.line)}/{m.stem}/{m.example}/{m.size_class}/{m.language}"


def records_csv(bench: Benchmarks) -> str:
    """Every cell as one CSV row: its record id, its hardware line, its record fields and its census count."""
    rows = [_flat(bench, m) for m in bench.measurements]
    fields = [
        "record_id",
        "hardware",
        *[f.name for f in dataclasses.fields(Measurement)],
        *CENSUS_FIELDS,
        "source_changed",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def records_page(bench: Benchmarks) -> str:
    stamp = span(m.measured_at for m in bench.measurements)
    drift = [m for m in bench.measurements if source_changed(bench, m)]
    lead = [
        LEAD,
        f"{len(bench.measurements)} cells from {len(bench.measurements) + bench.superseded} run records, measured "
        f"{stamp}; {bench.superseded} run records were superseded by a later run of their cell. The full table is "
        "[records.csv](records.csv), and [benchmarks.json](benchmarks.json) carries the same rows under `records`.",
        left_out(bench),
        "Layers: [headline](index.md), [compatibility](compatibility.md).",
    ]
    out = header("Raw records", lead)
    out += [
        "## Cells by hardware line",
        "",
        *table(["Hardware", "Cells", *STATUSES], set(range(1, 2 + len(STATUSES))), _by_line(bench)),
        "",
    ]
    out += ["## Files", "", *table(["File", "Machine", "Cells", "Measured"], {2}, _files(bench)), ""]
    out += ["## Source changed since measurement", "", *_drift_lines(bench, drift)]
    return "\n".join(out) + "\n"


def _flat(bench: Benchmarks, m: Measurement) -> dict[str, object]:
    row: dict[str, object] = {"record_id": record_id(m), "hardware": hardware_slug(m)}
    row |= dataclasses.asdict(m) | {
        "conditions": json.dumps(dataclasses.asdict(m.conditions)) if m.conditions else "",
        "disputed_ns": json.dumps(m.disputed_ns) if m.disputed_ns else "",
        "failures": json.dumps(m.failures) if m.failures else "",
    }
    count = bench.count(m.example, m.language)
    row |= {
        "census_measured_at": None if count is None else count.measured_at,
        "census_source_sha256": None if count is None else count.source_sha256,
        "census_tokens_implementation": None if count is None else count.tokens_implementation,
        "census_deepseek_implementation": None if count is None else count.deepseek_implementation,
        "census_kimi_implementation": None if count is None else count.kimi_implementation,
        "census_lines_implementation": None if count is None else count.lines_implementation,
        "source_changed": source_changed(bench, m),
    }
    return row


def hardware_slug(m: Measurement) -> str:
    """The slug of the hardware line a record was measured on, `unknown` included."""
    return line_slug(m.host, m.line)


def source_changed(bench: Benchmarks, m: Measurement) -> bool:
    """Whether the file's bytes now differ from the bytes the record measured, when the census counted the file."""
    return bench.stale(m)


def _by_line(bench: Benchmarks) -> list[list[str]]:
    rows = []
    for hw in bench.hardware:
        cells = [m for m in bench.measurements if m.host == hw.host and m.line is hw.ran_on]
        status = Counter(m.status for m in cells)
        rows.append([link(hw.label, f"hardware/{hw.slug}.md"), str(len(cells)), *[str(status[s]) for s in STATUSES]])
    return rows


def _files(bench: Benchmarks) -> list[list[str]]:
    by_stem: dict[str, list[Measurement]] = {}
    for m in bench.measurements:
        by_stem.setdefault(m.stem, []).append(m)
    return [
        [
            stem,
            cells[0].machine,
            str(len(cells)),
            span(m.measured_at for m in cells),
        ]
        for stem, cells in sorted(by_stem.items())
    ]


def _drift_lines(bench: Benchmarks, drift: Sequence[Measurement]) -> list[str]:
    if not drift:
        return ["No cell was measured on a source the file has since changed."]
    rows = []
    for m in sorted(drift, key=lambda m: (m.example, m.language, size_of(m.size_class))):
        count = bench.count(m.example, m.language)
        rows.append(
            [
                record_id(m),
                (m.source_sha256 or "")[:12],
                ((count.source_sha256 if count else None) or "")[:12],
            ]
        )
    lines = [
        f"{len(drift)} cells were measured on a version of their file that has since changed. Their speed is from the "
        "old source; rerun the example to measure the file as it stands.",
        "",
    ]
    return [*lines, *table(["Record", "Measured source (sha256)", "Current source (sha256)"], set(), rows), ""]
