"""How much faster krn is than the fastest other language in every cell, by a hierarchical BEST (Kruschke 2013,
"Bayesian estimation supersedes the t test") on processes, the unit a rerun varies in.

It ranks the steady series (`kbench.protocol`), the runtime of a warmed machine repeating work, never the isolated
call's latency. A steady sample is a batch of back-to-back calls between two synchronizes on a host clock, the host
process's for a Python language and the child's own for Mojo and Julia, so both clocks rank. The rows are a campaign's
(`kbench.campaign`): every row carries its session, and only `correct` rows count. A cell is
one GPU (the machine's name for it and the ordinal the process saw, one name for every language, whose own device
labels differ), example, number type, size class and harness (`kbench.harness`), so rows timed under different
harnesses never share a cell. A version is a language in an environment (`torch@bench`); a version whose timing code
changed within the rows is refused, and so are two rows of one session in one cell. Each process of a version gives one
observation, the log of its median, with that median's standard error from its own samples (1.2533 x 1.4826 x their MAD
over the root of their effective count, which their autocorrelation lowers). The model gives every version in every
cell its own location, the log of its typical time, under a Normal(cell mean, 1) prior. Each cell's spread between
processes is log-normal around a typical spread of its version on its device (prior median 1%), so a cell with few
processes borrows the spread its version's other cells show, and a cell whose processes disagree keeps its own wider
spread. An observation is Normal around its location, of scale the spread and the median's own error combined: a
process that lands in another performance mode, two of three agreeing and the third 10% away (triton and torch on
crimson, 2026-11-23), is the variance between processes a rerun meets, so it widens its cell's spread rather than being
discounted as an outlier, which also left a heavy-tailed posterior torn between modes. All cells are fitted at
once by NUTS.

The speedup of a cell is exp(μ_other - μ_krn) of each side's best version. With `--select`, each side's best version
in a cell is the one fastest in most posterior draws of a fit of the selecting campaign, and the speedup is estimated in
the other campaigns, so picking the fastest by its noise does not flatter the side with more versions. Without it, both
minima are taken in every posterior draw, which still leans toward the side with more near-tied versions. Above 1, krn
is faster. Rows rejected for drift are kept, since dropping them dropped one side's slower processes more often than
the other's; their share is reported.

A cell's verdict compares the 95% highest density interval of its speedup with the region of practical equivalence, a
speedup within 1% of 1: `faster` above it, `slower` below it, `equivalent` inside it, `undecided` across its edge.

Calibration: an A/A pair (`--aa torch@krn=torch@bench`) compares one language in two environments in every cell; it
holds when no cell comes out `faster` or `slower`. The first version of a pair is a calibration twin and never
competes. `best-replication` fits two campaigns apart: it holds when no cell is decided differently by the two and each
decides at least 75% of all the cells either fitted.
"""

import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from itertools import groupby
from pathlib import Path
from typing import Annotated

import arviz
import cyclopts
import duckdb
import numpy as np
import pymc
import xarray

from .. import languages
from .._values import value
from ..protocol import Protocol
from .board import Board, interval
from .constants import HDI, NS_PER_MS
from .lake import ReportError
from .markdown import table
from .peaks import PeakTable

CAMPAIGNS = "__CAMPAIGNS__"
COLUMNS = """{example: 'VARCHAR', dtype: 'VARCHAR', gpu: 'VARCHAR', device_index: 'INTEGER', size_class: 'VARCHAR',
    harness_sha: 'VARCHAR',
    harness: 'STRUCT(code VARCHAR)', language: 'VARCHAR', status: 'VARCHAR', clock: 'VARCHAR', ran_on: 'VARCHAR',
    rejected: 'BOOLEAN', steady_median_ns: 'DOUBLE', steady_samples_ns: 'BIGINT[]', steady_effective: 'DOUBLE',
    steady_drift: 'DOUBLE', bytes: 'DOUBLE', peak_device_bytes: 'BIGINT',
    session: 'STRUCT(campaign VARCHAR, environment VARCHAR, replicate INTEGER, "order" INTEGER)'}"""
DECIDED_FLOOR = 0.75  # the share of cells a campaign must decide for its replication to hold
DRAWS = 2000  # posterior draws per chain
FILES = "__FILES__"
MEDIAN_ERROR = 1.2533 * 1.4826  # a median's standard error over a MAD, times the root of the count, for normal samples
PROCESSES = f"""
SELECT gpu || ' #' || COALESCE(device_index, 0) AS device, example, COALESCE(NULLIF(dtype, ''), 'float32') AS dtype,
       size_class, harness_sha AS harness,
       language || '@' || session.environment AS version, harness.code AS code,
       session.campaign || ':' || session.environment || ':' || session.replicate || ':' || session."order" AS session,
       ln(steady_median_ns) AS log_median,
       {MEDIAN_ERROR} * list_aggregate(list_transform(steady_samples_ns, lambda x: ln(x)), 'mad')
           / sqrt(steady_effective)
           AS log_error,
       session.campaign AS campaign,
       NOT steady_drift BETWEEN {Protocol().drift_low} AND {Protocol().drift_high} AS drifted,
       bytes, peak_device_bytes AS memory
FROM read_json({FILES}, format = 'array', columns = {COLUMNS})
WHERE status = 'correct' AND clock IN ('host', 'child') AND ran_on = 'gpu' AND len(steady_samples_ns) > 1
      AND session IS NOT NULL
      AND {CAMPAIGNS}
ORDER BY device, example, dtype, size_class, harness, version
"""
ROPE = 1.01  # a speedup within this factor of 1 either way is practically equivalent
INTRO = f"""# krn against the fastest other language, by hierarchical BEST

Generated by `python -m kbench.report best`; do not edit by hand.

A cell is one device, example, number type, size class and harness. A version is a language in an environment. Each
process gives one observation, the log of its median; the model fits every version's typical time in every cell and
one spread between processes per version and device, shared by its cells. The speedup is krn's best version against
the best other version, above 1 when krn is faster, with its {HDI:.0%} highest density interval (HDI). The verdict
compares the HDI with the region of practical equivalence, a speedup within {ROPE - 1:.0%} of 1: `faster` above it,
`slower` below it, `equivalent` inside it, `undecided` across its edge. The best columns name each side's version, with
the share of draws it was fastest in.
"""
# nutpie fits this model twice as fast as PyMC's own sampler and NumPyro, with speedups equal to 0.12% (r6 rows, 3516
# processes, 2026-11-23)
SAMPLER = "nutpie"
# the HalfNormal scale of how far a cell's spread strays from its version's typical one, in log units
SCATTER_PRIOR = 1.0
SEED = 2026
TYPICAL_SCALE = 1.5  # the typical spread's prior width in log units: from 0.05% to 20% within two of them
TYPICAL_SPREAD = 0.01  # the prior median of a version's typical spread between processes, on the log scale
UNDECIDED = "undecided"
VERDICTS = ("faster", "equivalent", UNDECIDED, "slower")
LOG = logging.getLogger(__name__)

type Cell = tuple[str, str, str, str, str]  # device, example, number type, size class, harness digest
type Side = Callable[[str], bool]


@value
class Process:
    """One process of a version in a cell: the log of its median and that median's standard error from its samples,
    its timing code's digest, its session and campaign, whether the protocol rejected its drift, the bytes its call
    moves and the most device memory it held."""

    device: str
    example: str
    dtype: str
    size_class: str
    harness: str
    version: str
    code: str | None
    session: str
    log_median: float
    log_error: float
    campaign: str
    drifted: bool
    bytes: float
    memory: int | None

    @property
    def cell(self) -> Cell:
        return self.device, self.example, self.dtype, self.size_class, self.harness


@value
class Estimate:
    """One comparison in one cell: each side's version, the share of draws it was fastest in and its typical time, the
    speedup's median and HDI, the probability that the first side is faster, and the verdict."""

    device: str
    example: str
    dtype: str
    size_class: str
    harness: str
    first: str
    first_share: float
    first_ns: float
    second: str
    second_share: float
    second_ns: float
    speedup: float
    low: float
    high: float
    faster: float
    verdict: str

    @property
    def cell(self) -> Cell:
        return self.device, self.example, self.dtype, self.size_class, self.harness


@value
class Layout:
    """The processes as the model reads them: each process's unit (its version in its cell), each unit's group (its
    version on its device), and the arrays of medians, errors, counts and means the model takes."""

    units: list[tuple[Cell, str]]
    groups: list[tuple[str, str]]
    unit: np.ndarray
    group: np.ndarray
    observed: np.ndarray
    error: np.ndarray
    center: np.ndarray
    counts: np.ndarray
    mean: np.ndarray
    typical_error: np.ndarray

    @classmethod
    def of(cls, processes: Sequence[Process]) -> Layout:
        """The layout of `processes`, refused where a version never has two processes in one cell."""
        units = sorted({(process.cell, process.version) for process in processes})
        groups = sorted({(version, cell[0]) for cell, version in units})
        unit_of, group_of = ({key: index for index, key in enumerate(keys)} for keys in (units, groups))
        unit = np.array([unit_of[process.cell, process.version] for process in processes])
        observed = np.array([process.log_median for process in processes])
        error = np.nan_to_num(np.array([process.log_error for process in processes]))
        counts = np.bincount(unit, minlength=len(units))
        group = np.array([group_of[version, cell[0]] for cell, version in units])
        Layout._require_replicated(groups=groups, group=group, counts=counts)
        return cls(
            units=units,
            groups=groups,
            unit=unit,
            group=group,
            observed=observed,
            error=error,
            center=Layout._cell_means(processes, units),
            counts=counts,
            mean=np.bincount(unit, weights=observed, minlength=len(units)) / counts,
            typical_error=np.bincount(unit, weights=error, minlength=len(units)) / counts,
        )

    @staticmethod
    def _cell_means(processes: Sequence[Process], units: Sequence[tuple[Cell, str]]) -> np.ndarray:
        """The mean log median of each unit's cell, the center of its location's prior."""
        ordered = sorted(processes, key=lambda p: p.cell)
        by_cell = {cell: [p.log_median for p in group] for cell, group in groupby(ordered, lambda p: p.cell)}
        return np.array([np.mean(by_cell[cell]) for cell, _ in units])

    @staticmethod
    def _require_replicated(*, groups: Sequence[tuple[str, str]], group: np.ndarray, counts: np.ndarray) -> None:
        """Refuse a version that never has two processes in one cell.

        The spread between such a version's processes is unknown."""
        if missing := sorted(set(groups) - {groups[g] for g, n in zip(group, counts, strict=True) if n > 1}):
            raise ReportError(
                f"no cell holds two processes of {missing}, so the spread between their processes is unknown; "
                "give the campaign at least two replicates"
            )


class Posterior:
    """The fitted model of a set of processes: the posterior draws of every version's log typical time in every cell."""

    @property
    def cells(self) -> list[Cell]:
        return sorted({cell for cell, _ in self._units})

    @staticmethod
    def _sample(layout: Layout) -> xarray.Dataset:
        """The posterior of the model over `layout`, by NUTS."""
        with pymc.Model():
            # each cell's spread between processes, log-normal around its version's typical spread on its device: most
            # cells' processes agree to 0.1%, while some disagree by 6% (torch at one row of a million, crimson,
            # 2026-11-23), which one spread a version cannot hold without calling the noisy cells' processes outliers
            typical = pymc.Normal("typical", mu=np.log(TYPICAL_SPREAD), sigma=TYPICAL_SCALE, shape=len(layout.groups))
            scatter = pymc.HalfNormal("scatter", sigma=SCATTER_PRIOR, shape=len(layout.groups))
            offset = pymc.Normal("offset", mu=0.0, sigma=1.0, shape=len(layout.units))
            spread = pymc.math.exp(typical[layout.group] + scatter[layout.group] * offset)
            # each location is its processes' mean plus a standard offset times the width the spread gives it, the same
            # model as a Normal(center, 1) location, with its prior and the Jacobian of the change of variable added,
            # which scales every offset alike for NUTS however few processes or precise a median a cell has
            width = pymc.math.sqrt(spread**2 + layout.typical_error**2) / np.sqrt(layout.counts)
            standard = pymc.Flat("standard", shape=len(layout.units))
            location = pymc.Deterministic("location", layout.mean + width * standard)
            pymc.Potential("prior", pymc.logp(pymc.Normal.dist(mu=layout.center, sigma=1.0), location).sum())
            pymc.Potential("jacobian", pymc.math.log(width).sum())
            scale = pymc.math.sqrt(spread[layout.unit] ** 2 + layout.error**2)
            pymc.Normal("medians", mu=location[layout.unit], sigma=scale, observed=layout.observed)
            trace = pymc.sample(draws=DRAWS, chains=4, random_seed=SEED, progressbar=False, nuts_sampler=SAMPLER)
        return trace.posterior

    def __init__(self, processes: Sequence[Process]) -> None:
        layout = Layout.of(processes)
        posterior = Posterior._sample(layout)
        if (worst := float(arviz.rhat(posterior)["location"].max())) > 1.01:
            LOG.warning("the chains disagree: the largest R-hat of a location is %.3f", worst)
        self._units = layout.units
        self._draws = posterior["location"].values.reshape(-1, len(layout.units))
        typical = np.exp(np.median(posterior["typical"].values, axis=(0, 1)))
        self.spreads = {group: float(spread) for group, spread in zip(layout.groups, typical, strict=True)}

    def _side(self, cell: Cell, keep: Side, without: frozenset[str]) -> tuple[np.ndarray, str, float] | None:
        """The per-draw minimum over the versions of `cell` that `keep` admits and `without` does not name.

        With it come the version most often the minimum and its share of the draws; None where no version is
        admitted."""
        if not (kept := {v: d for v, d in self.locations(cell, without).items() if keep(v)}):
            return None
        draws = np.column_stack(list(kept.values()))
        winner, count = Counter(np.argmin(draws, axis=1).tolist()).most_common(1)[0]
        return draws.min(axis=1), list(kept)[winner], count / len(draws)

    def compare(
        self, cell: Cell, *, first: Side, second: Side, without: frozenset[str] = frozenset()
    ) -> Estimate | None:
        """The best of `second` over the best of `first` in `cell`, above 1 when `first` is faster.

        Versions `without` names take no side. None where a side has no version in the cell."""
        if (ours := self._side(cell, first, without)) is None or (theirs := self._side(cell, second, without)) is None:
            return None
        speedup = np.exp(theirs[0] - ours[0])
        low, high = interval(speedup)
        device, example, dtype, size_class, harness = cell
        return Estimate(
            device=device,
            example=example,
            dtype=dtype,
            size_class=size_class,
            harness=harness,
            first=ours[1],
            first_share=ours[2],
            first_ns=float(np.exp(np.median(ours[0]))),
            second=theirs[1],
            second_share=theirs[2],
            second_ns=float(np.exp(np.median(theirs[0]))),
            speedup=float(np.median(speedup)),
            low=low,
            high=high,
            faster=float((speedup > 1).mean()),
            verdict=_verdict(low, high),
        )

    def locations(self, cell: Cell, without: frozenset[str] = frozenset()) -> dict[str, np.ndarray]:
        """The draws of the log typical time of every version in `cell` that `without` does not name.

        Each is a float64 array of shape (draws,), one value per posterior draw of every chain."""
        return {
            version: self._draws[:, index]
            for index, (c, version) in enumerate(self._units)
            if c == cell and version not in without
        }

    def versus(self, twins: frozenset[str], chosen: dict[Cell, Estimate] | None = None) -> list[Estimate]:
        """krn's best against the best other language in every cell that has both, `twins` left out.

        With `chosen`, each side is the version another fit chose in that cell, and a cell it has no choice for is
        left out."""
        sides = {cell: (languages.is_ours, _is_theirs) for cell in self.cells}
        if chosen is not None:
            sides = {
                cell: (chosen[cell].first.__eq__, chosen[cell].second.__eq__) for cell in self.cells if cell in chosen
            }
        found = (self.compare(cell, first=ours, second=theirs, without=twins) for cell, (ours, theirs) in sides.items())
        return [estimate for estimate in found if estimate is not None]


@value
class Replication:
    """How two campaigns' verdicts agree over the union of their cells: a cell one lacks is undecided there. It holds
    when no cell is decided differently and each campaign decides at least `DECIDED_FLOOR` of the cells."""

    agreement: dict[tuple[str, str], int]
    contradictions: int
    decided: tuple[float, float]

    @classmethod
    def of(cls, *, first: Mapping[Cell, Estimate], second: Mapping[Cell, Estimate]) -> Replication:
        verdicts = [
            (_verdict_of(first, cell), _verdict_of(second, cell)) for cell in sorted(first.keys() | second.keys())
        ]
        agreement = Counter(verdicts)
        contradictions = sum(n for (a, b), n in agreement.items() if a != b and UNDECIDED not in (a, b))
        decided = [sum(pair[side] != UNDECIDED for pair in verdicts) / len(verdicts) for side in (0, 1)]
        return cls(agreement=dict(agreement), contradictions=contradictions, decided=(decided[0], decided[1]))

    @property
    def cells(self) -> int:
        return sum(self.agreement.values())

    @property
    def verdict(self) -> str:
        return "holds" if self.contradictions == 0 and min(self.decided) >= DECIDED_FLOOR else "fails"

    def lines(self, *, first: str, second: str) -> list[str]:
        """The report: the verdict and the table of verdict pairs."""
        return [
            f"# Replication of {first} by {second}",
            "",
            f"{self.cells} cells, {self.contradictions} decided differently, decided shares {self.decided[0]:.2f} and "
            f"{self.decided[1]:.2f} against a floor of {DECIDED_FLOOR:.2f}: the replication {self.verdict}.",
            "",
            *table((first, second, "cells"), (2,), ([a, b, str(n)] for (a, b), n in sorted(self.agreement.items()))),
        ]


def write_best(
    folders: Annotated[list[Path], cyclopts.Parameter(help="the folders whose bench JSON files hold the rows")],
    out: Annotated[Path, cyclopts.Parameter(help="the Markdown file the report goes to; the estimates go beside it")],
    *,
    campaigns: Annotated[list[str] | None, cyclopts.Parameter(help="only the rows of these campaigns")] = None,
    aa: Annotated[
        list[str] | None, cyclopts.Parameter(help="A/A pairs `twin=version`, as torch@krn=torch@bench")
    ] = None,
    select: Annotated[
        str | None, cyclopts.Parameter(help="the campaign that chooses each side's version, left out of the estimate")
    ] = None,
) -> None:
    """Write the BEST report of krn against the fastest other language in every cell, and the leaderboard.

    The leaderboard of every version goes beside the report, as `leaderboard.md`."""
    pairs = [_pair(text) for text in aa or ()]
    twins = frozenset(twin for twin, _ in pairs)
    processes = [p for p in _processes(folders, campaigns) if p.campaign != select]
    chosen = None if select is None else {e.cell: e for e in Posterior(_processes(folders, [select])).versus(twins)}
    posterior = Posterior(processes)
    if not (estimates := posterior.versus(twins, chosen)):
        raise ReportError("no cell has both a krn row and another language's row with samples")
    checks = {pair: _aa(posterior, *pair) for pair in pairs}
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [INTRO, *_drift(processes), *_spreads(posterior), *_aa_report(checks), *_report(estimates)]
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps([asdict(estimate) for estimate in estimates], indent=1))
    Board(posterior, processes, twins=twins, peaks=PeakTable.load()).write(out.with_name("leaderboard.md"))
    LOG.info("wrote %d cells to %s", len(estimates), out)


def write_replication(
    folders: Annotated[list[Path], cyclopts.Parameter(help="the folders whose bench JSON files hold both campaigns")],
    out: Annotated[Path, cyclopts.Parameter(help="the Markdown file the report goes to")],
    *,
    first: Annotated[str, cyclopts.Parameter(help="the first campaign, `name@seed`")],
    second: Annotated[str, cyclopts.Parameter(help="the second campaign")],
    twins: Annotated[list[str] | None, cyclopts.Parameter(help="calibration twins, which never compete")] = None,
) -> None:
    """Fit two campaigns apart and write how their verdicts agree.

    A replication holds when no cell is decided differently by the two campaigns, and each decides at least the floor's
    share of all the cells either fitted; a cell one campaign lacks counts as undecided there."""
    left_out = frozenset(twins or ())
    fits = [{e.cell: e for e in Posterior(_processes(folders, [name])).versus(left_out)} for name in (first, second)]
    replication = Replication.of(first=fits[0], second=fits[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(replication.lines(first=first, second=second)) + "\n")
    LOG.info(
        "replication %s: %d contradictions in %d cells",
        replication.verdict,
        replication.contradictions,
        replication.cells,
    )


def _processes(folders: Sequence[Path], campaigns: Sequence[str] | None) -> list[Process]:
    """Every usable process of the JSON files in `folders`, of the named campaigns when given.

    Two rows of one session in one cell, and a version timed by two different codes, are refused."""
    files = [path for folder in folders for path in sorted(folder.glob("*.json"))]
    if not files:
        raise ReportError(f"no bench JSON under {', '.join(map(str, folders))}")
    where = "true" if campaigns is None else "campaign IN (" + ", ".join(f"'{name}'" for name in campaigns) + ")"
    query = PROCESSES.replace(FILES, "[" + ", ".join(f"'{path}'" for path in files) + "]").replace(CAMPAIGNS, where)
    cursor = duckdb.connect().execute(query)
    columns = [column[0] for column in cursor.description]
    processes = [Process(**dict(zip(columns, row, strict=True))) for row in cursor.fetchall()]
    _refuse_ambiguous(processes)
    return processes


def _refuse_ambiguous(processes: Sequence[Process]) -> None:
    """Refuse no processes, two rows of one session in one cell, or a version timed by two codes."""
    if not processes:
        raise ReportError("no correct campaign row with samples passed the filters")
    if repeated := [key for key, n in Counter((p.session, p.cell) for p in processes).items() if n > 1]:
        raise ReportError(f"{len(repeated)} cells hold two rows of one session, as {repeated[0]}: a rerun shares out")
    codes = {(p.version, p.code) for p in processes}
    if changed := sorted({version for version, n in Counter(version for version, _ in codes).items() if n > 1}):
        raise ReportError(f"the timing code of {changed} changed within these rows; compare one code at a time")


def _aa(posterior: Posterior, first: str, second: str) -> list[Estimate]:
    """The A/A comparison of two versions in every cell that has both."""
    estimates = (posterior.compare(cell, first=first.__eq__, second=second.__eq__) for cell in posterior.cells)
    return [estimate for estimate in estimates if estimate is not None]


def _pair(text: str) -> tuple[str, str]:
    first, _, second = text.partition("=")
    if not second:
        raise ReportError(f"an A/A pair is written `twin=version`, not {text!r}")
    return first, second


def _is_theirs(version: str) -> bool:
    return not languages.is_ours(version)


def _verdict_of(fit: Mapping[Cell, Estimate], cell: Cell) -> str:
    return fit[cell].verdict if cell in fit else UNDECIDED


def _verdict(low: float, high: float) -> str:
    """Where the HDI of a speedup lies against the region of practical equivalence."""
    if low > ROPE:
        return "faster"
    if high < 1 / ROPE:
        return "slower"
    return "equivalent" if low >= 1 / ROPE and high <= ROPE else "undecided"


def _drift(processes: Sequence[Process]) -> list[str]:
    """The share of each version's processes whose drift the protocol rejected, all of them kept."""
    rows = []
    for version, group in groupby(sorted(processes, key=lambda p: p.version), key=lambda p: p.version):
        flags = [process.drifted for process in group]
        rows.append([version, str(len(flags)), f"{sum(flags) / len(flags):.2f}"])
    return ["## Processes and drift", "", *table(("version", "processes", "drift rejected"), (1, 2), rows), ""]


def _spreads(posterior: Posterior) -> list[str]:
    """The posterior median spread between processes of each version on each device, in percent."""
    rows = [
        [device, version, f"{np.expm1(spread):.2%}"] for (version, device), spread in sorted(posterior.spreads.items())
    ]
    return ["## Spread between processes", "", *table(("device", "version", "spread"), (2,), rows), ""]


def _aa_report(checks: dict[tuple[str, str], list[Estimate]]) -> list[str]:
    """Each A/A pair's verdicts over its cells, its largest departure, and whether it holds.

    A pair holds when it has cells and none comes out `faster` or `slower`; a pair with no cell fails."""
    if not checks:
        return []
    rows = []
    for (first, second), found in checks.items():
        largest = max((abs(np.log(e.speedup)) for e in found), default=float("nan"))
        holds = bool(found) and not any(e.verdict in ("faster", "slower") for e in found)
        rows.append([f"{first} = {second}", str(len(found)), *_counts(found), f"{largest:.2%}", str(holds)])
        if not found:
            LOG.warning("the A/A pair %s = %s shares no cell, so the calibration fails", first, second)
    header = ("pair", "cells", *VERDICTS, "largest |log ratio|", "holds")
    return ["## A/A", "", *table(header, range(1, 7), rows), ""]


def _counts(estimates: Sequence[Estimate]) -> list[str]:
    return [str(sum(e.verdict == verdict for e in estimates)) for verdict in VERDICTS]


def _report(estimates: Sequence[Estimate]) -> list[str]:
    """The summary of each device, example and number type, then every cell."""
    lines = ["## Summary", ""]
    lines += table(
        ("device", "example", "type", "cells", *VERDICTS, "median speedup", "lowest"),
        range(3, 10),
        (_summary(key, list(group)) for key, group in groupby(estimates, _group)),
    )
    for (device, example, dtype), group in groupby(estimates, _group):
        lines += ["", f"## {device}, {example}, {dtype}", ""]
        lines += table(
            (
                "size",
                "krn best",
                "krn ms",
                "other best",
                "other ms",
                "speedup",
                f"{HDI:.0%} HDI",
                "P(faster)",
                "verdict",
            ),
            (2, 4, 5, 6, 7),
            (_cell(estimate) for estimate in group),
        )
    return lines


def _group(estimate: Estimate) -> tuple[str, str, str]:
    return estimate.device, estimate.example, estimate.dtype


def _summary(key: tuple[str, str, str], group: Sequence[Estimate]) -> list[str]:
    speedups = [estimate.speedup for estimate in group]
    return [*key, str(len(group)), *_counts(group), f"{np.median(speedups):.3f}", f"{min(speedups):.3f}"]


def _cell(estimate: Estimate) -> list[str]:
    return [
        estimate.size_class.removeprefix("grid:"),
        f"{estimate.first} ({estimate.first_share:.0%})",
        f"{estimate.first_ns / NS_PER_MS:.4f}",
        f"{estimate.second} ({estimate.second_share:.0%})",
        f"{estimate.second_ns / NS_PER_MS:.4f}",
        f"{estimate.speedup:.3f}",
        f"[{estimate.low:.3f}, {estimate.high:.3f}]",
        f"{estimate.faster:.3f}",
        estimate.verdict,
    ]
