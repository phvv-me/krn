"""Write the kernelbench pages from the lake: the headline, one page per hardware line, example and language, the
compatibility matrix, the raw records as a CSV beside their page, and benchmarks.json for the site.

Every number is read from the records the bench plugin wrote and the lake keeps, and from the census of the version
files. A version with no timing reads with its status, never as a time, and a cell never compares two size classes or
two devices. The pages hold the float32 rows of the named size classes; every number type and grid cell ranks in the
BEST leaderboard (`kbench.report best`).
"""

import hashlib
import json
import logging
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import cyclopts

from ..common import GRID, RUNG, SET
from ..host import machine_aliases
from ..records import SCALING, TOKENS
from .constants import CHILD_CLOCK, HOST_CLOCK
from .export import InputFile, Manifest, json_schema, payload
from .facts import load_maturity, load_targets
from .gold import GoldTable
from .lake import ReportError, query
from .markdown import GENERATED
from .model import Benchmarks, Intake, read_count, read_measurement
from .pages.compatibility import compatibility, compatibility_page
from .pages.example import example_page
from .pages.hardware import hardware_page
from .pages.headline import group_figures, headline, headline_page
from .pages.language import language_page
from .pages.raw import records_csv, records_page
from .peaks import PeakTable
from .ranks import language_order, pairs

QUERY = Path(__file__).with_name("sql") / "benchmarks.sql"
TARGETS = Path("krn/krn.py/tmp/report/targets.json")
MATURITY = Path("krn/krn.py/docs/maturity.md")
RECORDS_PLACEHOLDER = "__RECORDS__"
GENERATED_FOLDERS = ("hardware", "examples", "languages")
LOG = logging.getLogger(__name__)


def write_benchmarks(
    records: Annotated[str, cyclopts.Parameter(help="the glob of the bench JSON files the lake keeps")],
    out: Annotated[Path, cyclopts.Parameter(help="the directory the pages and benchmarks.json go to")],
    scratch: Annotated[Path, cyclopts.Parameter(help="the directory the query's CSV goes to")] = Path("tmp/report"),
    targets: Annotated[Path, cyclopts.Parameter(help="the target facts krn-report-targets exported")] = TARGETS,
    maturity: Annotated[Path, cyclopts.Parameter(help="the maturity table of krn's docs")] = MATURITY,
) -> None:
    """Write the kernelbench pages, records.csv and benchmarks.json from the lake to `out`. Run it from the workspace
    root, where the lake's paths resolve."""
    if not targets.exists():
        raise ReportError(f"no target facts at {targets}; run krn-report-targets first")
    sql = scratch / "benchmarks.sql"
    sql.parent.mkdir(parents=True, exist_ok=True)
    sql.write_text(QUERY.read_text().replace(RECORDS_PLACEHOLDER, records))
    rows = query(sql, scratch / "benchmarks.csv", Path.cwd())
    dated = [row for row in rows if row["measured_at"] or row["status"] == TOKENS]
    runs = [
        row
        for row in dated
        if row["status"] not in (TOKENS, SCALING)
        and RUNG not in row["size_class"]
        and not row["size_class"].startswith((GRID, SET))
    ]
    if not runs:
        raise ReportError(f"no kernelbench records match {records!r}; ingest them with mb data lake ingest")
    hosts = _short_names(runs, machine_aliases())
    peaks, gold = PeakTable.load(), GoldTable.load()
    kept = [row for row in runs if row["clock"] in (HOST_CLOCK, CHILD_CLOCK) or not row["median_ns"]]
    if not kept:
        raise ReportError(f"no kernelbench record on the host or child clock matches {records!r}")
    held = {Path(row["filename"]).name for row in rows}
    intake = Intake(
        dropped=len(_on_disk(records) - held),
        undated=len(rows) - len(dated),
        clock_rejected=len(runs) - len(kept),
    )
    bench = Benchmarks(
        [read_measurement(row, hosts, peaks) for row in kept],
        [read_count(row) for row in dated if row["status"] == TOKENS],
        gold,
        intake,
    )
    found = pairs(bench)
    languages = language_order(bench, found)
    board = headline(bench, found)
    states = compatibility(bench, languages)
    figures = group_figures(found)
    facts, families = load_targets(targets), load_maturity(maturity)
    manifest = _manifest(rows, bench, [(targets, len(facts)), (maturity, len(families))])
    pages = {
        "index.md": headline_page(board, bench),
        "compatibility.md": compatibility_page(bench, states, languages, facts, families),
        "records.md": records_page(bench),
        **{f"hardware/{hw.slug}.md": hardware_page(bench, hw, peaks) for hw in bench.hardware},
        **{f"examples/{example}.md": example_page(bench, example, found) for example in bench.examples},
        **{f"languages/{language}.md": language_page(bench, language, figures) for language in languages},
    }
    _write(out, pages)
    (out / "records.csv").write_text(records_csv(bench))
    feed = payload(bench, board, states, peaks, gold, facts, families, manifest)
    (out / "benchmarks.json").write_text(json.dumps(feed) + "\n")
    (out / "benchmarks.schema.json").write_text(json.dumps(json_schema(), indent=1) + "\n")
    LOG.info(
        "wrote %d pages, records.csv and benchmarks.json for %d cells to %s", len(pages), len(bench.measurements), out
    )


def _on_disk(records: str) -> set[str]:
    """The names of the bench files the glob matches on disk, which the lake may or may not hold."""
    return {path.name for path in Path().glob(records)}


def _manifest(rows: list[dict[str, str]], bench: Benchmarks, inputs: Sequence[tuple[Path, int]]) -> Manifest:
    """The inputs of one report with their hashes and row counts, and what the tables left out."""
    counted = Counter(row["filename"] for row in rows)
    return Manifest(
        files=[
            InputFile(name=Path(name).name, sha256=_sha256(Path(name)), rows=count)
            for name, count in sorted(counted.items())
        ],
        inputs=[InputFile(name=path.name, sha256=_sha256(path), rows=count) for path, count in inputs],
        dropped=bench.intake.dropped,
        undated=bench.intake.undated,
        clock_rejected=bench.intake.clock_rejected,
        orphans=len(bench.orphans),
        revision=_revision(),
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _revision() -> str | None:
    """The monorepo's commit, marked when the kbench package has uncommitted changes, so a feed names its generator."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    if not head:
        return None
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "packages/kbench"], capture_output=True, text=True, check=False
    ).stdout.strip()
    return f"{head} with uncommitted kbench changes" if dirty else head


def _write(out: Path, pages: dict[str, str]) -> None:
    """Write the pages to `out`. The layer folders are rebuilt, and a flat page of an older report that carries the
    marker is removed; a page written by another report (the GEMM page) lacks the marker and stays."""
    for folder in GENERATED_FOLDERS:
        shutil.rmtree(out / folder, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    for path in out.glob("*.md"):
        if path.name not in pages and GENERATED in path.read_text():
            path.unlink()
    for name, text in pages.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(text)


def _short_names(records: list[dict[str, str]], aliases: dict[str, str]) -> dict[tuple[str, str], str]:
    """The short name of each (device, file stem) pair. A file belongs to the machine its name starts with, so a run
    named for its variant (`pedro-cvlab-kb-tuned-run1`) is the alias's host, and so is a file written before the alias
    existed, which is named for the device. Any other stem is a host of its own, which tells two hosts sharing a device
    apart."""
    stems: dict[str, set[str]] = {}
    for record in records:
        stems.setdefault(record["machine"], set()).add(record["stem"])
    return {
        (device, stem): _host(device, stem, found, aliases.get(device))
        for device, found in stems.items()
        for stem in found
    }


def _host(device: str, stem: str, found: set[str], alias: str | None) -> str:
    """The host a file stem names on a device: the alias when the stem carries the alias or the device's own name as a
    whole dash-separated part (a round file is `r1-A-crimson-...`), and the stem itself otherwise. A device with a
    single stem is one host, which takes its alias."""
    if alias is None:
        return stem
    names = (alias, re.sub(r"[^a-z0-9]+", "-", device.lower()).strip("-"))
    own = len(found) == 1 or any(re.search(rf"(^|-){re.escape(name)}(-|$)", stem) for name in names)
    return alias if own else stem
