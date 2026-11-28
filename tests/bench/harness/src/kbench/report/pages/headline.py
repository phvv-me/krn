"""The headline: a table of the GPU lines and one of the CPU lines, each with every language on that line's device, its
code size, its speed over the reference route, its fraction of speed of light and its correctness, and the rows that
set krn against the best known row of each line."""

from collections import Counter, defaultdict
from collections.abc import Sequence

from ... import languages
from ..._values import value
from ...languages import Kind
from ...placement import RanOn
from ..constants import CHILD_CLOCK
from ..markdown import table
from ..model import (
    KRN,
    LAUNCH_BOUND,
    Benchmarks,
    Hardware,
    Measurement,
    base_of,
    geomean,
    present,
    size_of,
)
from ..ranks import TIE, Pair, language_order
from ..split import split_lines
from .common import (
    CAUSES,
    CAUSES_ANCHOR,
    CHILD_TEXT,
    FLAG_MARK,
    LAUNCH_BOUND_TEXT,
    LAUNCH_SENTENCE,
    NO_CORRECT,
    NO_PEAK,
    NO_REFERENCE,
    NOT_COMPARED,
    SIZE_TIE,
    STALE_MARK,
    causes_of,
    failure_text,
    gold_of,
    header,
    left_out,
    link,
    percent,
    size_band,
    span,
    status_text,
    variant_of,
    vendor_name,
    x,
)

STATIC_COLUMNS = [
    "Language",
    "Kind",
    "Variant",
    "Gold on (examples)",
    "Lines (geomean)",
    "Tokens DeepSeek V4.1 (geomean)",
    "Tokens Kimi K3.1 (geomean)",
    "Size vs krn",
]
NUMERIC = {4, 5, 6}
NO_COUNT = "no shared count"
NO_PAIR = "no pair of correct rows"
NO_CPU_BACKEND = "no CPU backend"
NOT_FOR_DEVICE = "not for this device"
NO_VERSION = "no version"
NEVER_RUN = "version never run"
NO_RECORD = "no record on this line"
Figures = dict[tuple[str, RanOn, str], list[Pair]]


@value
class Cell:
    """One language on one hardware line over the examples it has a version for: the geomean speedup over the
    reference route and the geomean fraction of speed of light, each over the examples that have it.

    `correct` counts the examples it is correct on, out of `written`. `outcomes` names the others: an example whose
    largest size class did not pass is counted under that outcome at its largest size. `flagged` counts the examples
    whose largest run carries a cause from `causes_of`, and `causes` counts those causes. The headline shows only the
    count,
    and the hardware page it links to names each cause. `ran` is False where the line has no record of the language, and
    then `reason` says why. `stale` marks a krn cell measured on an earlier source of its file.
    """

    ran: bool
    reason: str
    speedup: float | None
    fraction: float | None
    correct: int
    written: int
    outcomes: dict[str, int]
    causes: dict[str, int]
    flagged: int
    stale: bool
    child: bool
    launch: bool


@value
class Row:
    """One language's line of the headline: its kind, variant and the platforms it is the gold standard on, its code
    size over the examples it has a count for, its size ratio to krn over the examples both have, and its cell on
    each hardware line."""

    language: str
    base: str | None
    kind: Kind
    variant: str
    gold: str
    lines: float | None
    deepseek: float | None
    kimi: float | None
    counted: int
    size_ratio: float | None
    shared: int
    cells: dict[str, Cell]


@value
class Best:
    """The best known row of a hardware line: the geomean of its speedup and of its fraction of speed of light over
    the examples where it has one, and how many examples have one."""

    speedup: float | None
    fraction: float | None
    examples: int


@value
class Versus:
    """krn's geomean median ratio to the best known row of a hardware line, and the examples krn is faster on (below
    1 - TIE), tied on (within TIE) and slower on (above 1 + TIE)."""

    ratio: float | None
    faster: list[str]
    ties: list[str]
    slower: list[str]


@value
class Headline:
    """The headline rows of the records: the hardware lines and the languages in report order, and the best known and
    krn rows of each line keyed by the line's slug."""

    hardware: list[Hardware]
    rows: list[Row]
    best: dict[str, Best]
    versus: dict[str, Versus]


def group_figures(found: Sequence[Pair]) -> Figures:
    """The pairs of each (machine, device, language), so a cell reads its figures without a scan."""
    figures: defaultdict[tuple[str, RanOn, str], list[Pair]] = defaultdict(list)
    for pair in found:
        figures[pair.host, pair.ran_on, pair.language].append(pair)
    return figures


def headline(bench: Benchmarks, found: Sequence[Pair]) -> Headline:
    figures = group_figures(found)
    return Headline(
        hardware=bench.hardware,
        rows=[row_of(bench, language, figures) for language in language_order(bench, found)],
        best={hw.slug: _best(bench, hw) for hw in bench.hardware},
        versus={hw.slug: _versus(bench, hw) for hw in bench.hardware},
    )


def row_of(bench: Benchmarks, language: str, figures: Figures) -> Row:
    counts = present(bench.count(example, language) for example in bench.examples)
    ratios = present(bench.size_ratio(example, language) for example in bench.examples)
    return Row(
        language=language,
        base=None if base_of(language) == language else base_of(language),
        kind=bench.kinds[language],
        variant=variant_of(language),
        gold=gold_of(bench, language),
        lines=geomean(present(count.lines_implementation for count in counts)),
        deepseek=geomean(present(count.deepseek_implementation for count in counts)),
        kimi=geomean(present(count.kimi_implementation for count in counts)),
        counted=len(counts),
        size_ratio=geomean(ratios),
        shared=len(ratios),
        cells={hw.slug: cell_of(bench, hw, language, figures) for hw in bench.hardware},
    )


def cell_of(bench: Benchmarks, hw: Hardware, language: str, figures: Figures) -> Cell:
    """The cell of a language on one hardware line, from its records and the pairs of its figures."""
    written = sum(bench.written(example, language) for example in bench.examples)
    versions = [m for m in bench.measurements if m.host == hw.host and m.line is hw.ran_on and m.language == language]
    if not versions:
        return Cell(
            ran=False,
            reason=absent_reason(bench, hw, language, bench.examples),
            speedup=None,
            fraction=None,
            correct=0,
            written=written,
            outcomes={},
            causes={},
            flagged=0,
            stale=False,
            child=False,
            launch=False,
        )
    by_example: defaultdict[str, list[Measurement]] = defaultdict(list)
    for version in versions:
        by_example[version.example].append(version)
    correct, flagged, outcomes, causes = 0, 0, Counter[str](), Counter[str]()
    for example in bench.examples:
        rows = by_example.get(example)
        if rows is None:
            if bench.written(example, language):
                outcomes[NO_RECORD] += 1
            continue
        largest = max(rows, key=lambda row: size_of(row.size_class))
        if any(row.checked for row in rows):
            correct += 1
            if not largest.checked:
                outcomes[f"{_outcome(largest)} at its largest size"] += 1
        else:
            outcomes[_outcome(largest)] += 1
        if largest.failures:
            failed = "; ".join(dict.fromkeys(failure_text(status, error) for status, error in largest.failures))
            outcomes[f"another run did not time it: {failed}"] += 1
        found = causes_of(largest)
        flagged += bool(found)
        causes.update(found)
    pairs = figures.get((hw.host, hw.ran_on, language), [])
    return Cell(
        ran=True,
        reason="",
        speedup=geomean([pair.speedup.number for pair in pairs if pair.speedup is not None]),
        fraction=geomean([pair.fraction.number for pair in pairs if pair.fraction is not None]),
        correct=correct,
        written=written,
        outcomes=dict(outcomes),
        causes=dict(causes),
        flagged=flagged,
        stale=language == KRN and any(bench.stale(version) for version in versions),
        child=any(version.clock == CHILD_CLOCK for version in versions),
        launch=any(version.size_class == LAUNCH_BOUND and version.checked for version in versions),
    )


def cell_text(cell: Cell, slug: str, prefix: str = "") -> str:
    """The headline text of a cell: its speedup, fraction and correct count, then one flag count that links to the
    hardware page of the line, where each cause is named. `prefix` is the path from the page to the pages folder."""
    if not cell.ran:
        return cell.reason
    if cell.child:
        head = f"{CHILD_TEXT} · {cell.correct} of {cell.written} correct"
    elif cell.correct == 0:
        head = f"{NO_CORRECT} · 0 of {cell.written} correct"
    elif cell.speedup is None and cell.launch:
        head = f"{LAUNCH_BOUND_TEXT} · {cell.correct} of {cell.written} correct"
    else:
        speed = NO_REFERENCE if cell.speedup is None else x(cell.speedup)
        fraction = NO_PEAK if cell.fraction is None else percent(cell.fraction)
        head = f"{speed} · {fraction} · {cell.correct} of {cell.written} correct"
    head += f" {STALE_MARK}" if cell.stale else ""
    if cell.flagged:
        head += " " + link(f"{FLAG_MARK} {cell.flagged}", f"{prefix}hardware/{slug}.md#{CAUSES_ANCHOR}")
    return head


def size_text(row: Row) -> str:
    """The size of a language against krn: its ratio and whether it is a tie, shorter or longer, over the examples
    both have. A library has no size competitor, and krn is its own reference."""
    if row.kind is Kind.LIBRARY:
        return NOT_COMPARED
    if row.size_ratio is None:
        return NO_COUNT
    if row.language == KRN:
        return f"krn itself, over {row.shared} examples"
    band = size_band(row.size_ratio)
    return f"{row.size_ratio:.2f} times krn's size ({band}), over {row.shared} examples both have"


def absent_reason(bench: Benchmarks, hw: Hardware, language: str, examples: Sequence[str]) -> str:
    """Why a language has no record on a hardware line over some examples: krn has no CPU route, the language targets
    another device for the line's vendor, the examples hold no version of it, no line ever ran it, or this line
    did not."""
    if language == KRN and hw.ran_on is RanOn.CPU:
        return NO_CPU_BACKEND
    if languages.get(language).expected_for(hw.vendor) is not hw.ran_on:
        return NOT_FOR_DEVICE
    written = [example for example in examples if bench.written(example, language)]
    if not written:
        return NO_VERSION
    if not any(bench.versions(example, language) for example in written):
        return NEVER_RUN
    return NO_RECORD


def _outcome(version: Measurement) -> str:
    return "timed without a check" if version.status == "timed" else status_text(version)


def _best(bench: Benchmarks, hw: Hardware) -> Best:
    speeds, fractions, examples = [], [], set()
    for example in bench.examples:
        speed = bench.known_speedup(hw.host, example, hw.ran_on)
        fraction = bench.known_fraction(hw.host, example, hw.ran_on)
        if speed is not None or fraction is not None:
            examples.add(example)
        if speed is not None:
            speeds.append(speed.number)
        if fraction is not None:
            fractions.append(fraction.number)
    return Best(speedup=geomean(speeds), fraction=geomean(fractions), examples=len(examples))


def _versus(bench: Benchmarks, hw: Hardware) -> Versus:
    found = {
        example: figure.number
        for example in bench.examples
        if (figure := bench.krn_vs_known(hw.host, example, hw.ran_on)) is not None
    }
    return Versus(
        ratio=geomean(list(found.values())),
        faster=[example for example, number in found.items() if number < 1 - TIE],
        ties=[example for example, number in found.items() if 1 - TIE <= number <= 1 + TIE],
        slower=[example for example, number in found.items() if number > 1 + TIE],
    )


def headline_page(board: Headline, bench: Benchmarks) -> str:
    out = header("Kernel leaderboard", [_intro(), _records(bench), left_out(bench)])
    for title, ran_on in (("GPU lines", RanOn.GPU), ("CPU lines", RanOn.CPU)):
        hardware = [hw for hw in board.hardware if hw.ran_on is ran_on]
        if hardware:
            out += [f"## Headline: {title}", "", *table(_columns(hardware), NUMERIC, _rows(board, hardware)), ""]
    out += [*_legend(bench), ""]
    out += [
        "## Same machine: GPU against CPU",
        "",
        "Each machine's best correct GPU row against its best correct CPU row, at the largest size class where both "
        "have one, so the two timings are of one size class. Each figure is GPU speed over CPU speed: 2.00x means "
        "the GPU row is twice as fast, and a figure below 1 means the GPU row is slower.",
        "",
        *split_lines(bench),
        "",
    ]
    out += [*_reading(), "", *_layers(bench)]
    return "\n".join(out) + "\n"


def _legend(bench: Benchmarks) -> list[str]:
    """The legend under the headline tables: what a ⚠ count means, and how many Apple cells rest on one run."""
    apple = [m for m in bench.measurements if m.vendor == "apple" and m.ns is not None]
    single = sum(m.runs == 1 for m in apple)
    return [
        f"⚠ n: n of the cell's examples have a largest run with a cause: {', '.join(CAUSES)}. Each ⚠ links to the "
        "hardware page of its line, where every cause is named under Causes by language. A cell with no correct row, "
        "or with examples that are not correct, names the reason (not installed, no wheel for this Python, unsupported "
        "and so on) in the Status column of that hardware page.",
        f"Apple cells are single runs: {single} of {len(apple)} timed Apple cells rest on one run of the file's "
        f"current source, and {len(apple) - single} on two or more. The Mac records one run per cell unless it is run "
        "twice on the same source.",
    ]


def _intro() -> str:
    return (
        "Every kernel and library language on every hardware line its device can run. A hardware line is one device of "
        "one machine "
        "where its calls ran: a GPU or a CPU, and each machine has one of each. A speed is a multiple of the "
        "reference route's speed on that line, torch eager on a GPU and NumPy on a CPU: 1.56x means 1.56 times "
        "the reference's speed, and higher is faster. A fraction is the share of its device's speed of light, the "
        "shortest time its work can take on the device's peak for the example's dtype. Rows are ordered by the "
        "geomean speed over the reference on the GPU lines, then on the CPU lines, highest first, with library "
        "references after the kernels. Sizes come from the minimized source of each version file, counted by the "
        f"DeepSeek V4.1 and Kimi K3.1 tokenizers. A speed ratio within {TIE:.0%} of 1 is a tie. {LAUNCH_SENTENCE} "
        "Mojo and Julia time inside their own child process, so their rows read `child clock, not ranked`."
    )


def _records(bench: Benchmarks) -> str:
    return (
        f"{len(bench.measurements)} cells from {len(bench.measurements) + bench.superseded} kept run records "
        f"({bench.superseded} superseded by a later run of the same cell), over {len(bench.examples)} examples, "
        f"measured {span(m.measured_at for m in bench.measurements)}. Token and line counts come from the census of "
        f"{span(count.measured_at for count in bench.counted.values())}."
    )


def _columns(hardware: Sequence[Hardware]) -> list[str]:
    return [*STATIC_COLUMNS, *[_hardware_heading(hw) for hw in hardware]]


def _rows(board: Headline, hardware: Sequence[Hardware]) -> list[list[str]]:
    rows = [_row_cells(row, hardware) for row in board.rows]
    best = [_best_text(board.best[hw.slug]) for hw in hardware]
    versus = [_versus_text(board.versus[hw.slug]) for hw in hardware]
    rows.append(_summary("Best known: fastest other correct row, torch included", best))
    rows.append(_summary("krn vs best known: geomean median ratio, below 1 is faster", versus))
    return rows


def _summary(label: str, cells: Sequence[str]) -> list[str]:
    return [label, *[""] * (len(STATIC_COLUMNS) - 1), *cells]


def _hardware_heading(hw: Hardware) -> str:
    return f"{hw.label} ({vendor_name(hw.vendor)}) · {link('page', f'hardware/{hw.slug}.md')}"


def _row_cells(row: Row, hardware: Sequence[Hardware]) -> list[str]:
    library = row.kind is Kind.LIBRARY
    name = link(row.language, f"languages/{row.language}.md")
    return [
        f"↳ {name}" if row.base else name,
        "library (reference)" if library else "kernel",
        row.variant,
        row.gold,
        _size_number(row.lines, library, row.counted),
        _size_number(row.deepseek, library, row.counted),
        _size_number(row.kimi, library, row.counted),
        size_text(row),
        *[cell_text(row.cells[hw.slug], hw.slug) for hw in hardware],
    ]


def _size_number(number: float | None, library: bool, counted: int) -> str:
    if number is None:
        return NO_COUNT
    return f"({number:,.1f}, n={counted})" if library else f"{number:,.1f}, n={counted}"


def _best_text(best: Best) -> str:
    if best.examples == 0:
        return NO_CORRECT
    speed = NO_REFERENCE if best.speedup is None else x(best.speedup)
    fraction = NO_PEAK if best.fraction is None else percent(best.fraction)
    return f"{speed} · {fraction} · over {best.examples} examples"


def _versus_text(versus: Versus) -> str:
    if versus.ratio is None:
        return NO_PAIR
    return (
        f"{versus.ratio:.2f} · {len(versus.faster)} faster ({_names(versus.faster)}) · "
        f"{len(versus.ties)} tied ({_names(versus.ties)}) · {len(versus.slower)} slower ({_names(versus.slower)})"
    )


def _names(examples: Sequence[str]) -> str:
    return ", ".join(examples) or "none"


def _layers(bench: Benchmarks) -> list[str]:
    hardware = ", ".join(link(hw.label, f"hardware/{hw.slug}.md") for hw in bench.hardware)
    examples = ", ".join(link(name, f"examples/{name}.md") for name in bench.examples)
    return [
        "## Layers",
        "",
        f"- Hardware lines: {hardware}.",
        f"- Examples: {examples}.",
        "- Languages: one page per language, with each example and hardware line and the size of its version, in "
        "`languages/`.",
        "- Compatibility: [which example and language run on which hardware](compatibility.md).",
        "- Raw records: [one row per cell, with its record id and file](records.md), and [records.csv](records.csv).",
        "- Export: [benchmarks.json](benchmarks.json), schema `krn.benchmarks` version 2.",
    ]


def _reading() -> list[str]:
    return [
        "## How to read it",
        "",
        "- **Speed**: the reference route's median over the version's, on the same hardware line at the largest "
        "size class where both are correct, then the geomean over the examples. `1.56x` is 1.56 times the "
        "reference's speed, and higher is faster. A library row is a reference, not a size competitor.",
        "- **% of speed of light**: the shortest time the work can take on the device's peak for the example's "
        "dtype (`[sol_unit]` in `peaks.toml`, fp32 where none is named), over the median. The work is the bytes "
        "moved and the flop counted for the example, and each peak carries its provenance on its hardware page. "
        "`no peak` names a device with no rate for that dtype, and the reason is on its page. A route that computes "
        "its dtype by emulation, such as fp64 on tensor cores (listed in `peaks.toml`), has no native peak: its cell "
        "reads `no peak`, and its layer pages say `emulated: no native peak`.",
        "- **Correct**: `k of n` counts the examples where the language is correct against the reference at some "
        "size class, out of the `n` examples it has a version for. A correct example whose largest size class did "
        "not pass is named after that outcome, and its speed is taken at the smaller class it passed. Why an example "
        "is not correct (`failed`, `timeout`, `unsupported`, `skipped`, `timed without a check`, `rejected`, "
        "`disputed`, or no record on the line) is named on the hardware page of its line; `unsupported` is also "
        "explained on the [compatibility page](compatibility.md).",
        "- **Empty cells**: `no version` (no example holds a version of the language), `not for this device` (the "
        "language targets another device for this vendor), `no CPU backend` (krn has no CPU route), `version never "
        "run` (a version exists, and no line ever ran it), and `no record on this line` (a version exists and another "
        "line ran it, but this one did not).",
        "- **Lines and tokens**: the minimized implementation of each version file (comments, docstrings and spare "
        "whitespace removed, the names it defines renamed), counted by DeepSeek V4.1 "
        "(deepseek-ai/DeepSeek-V4.1-Flash-1017 at revision 1bae0e10) and Kimi K3.1 (moonshotai/Kimi-K3.1-Pro at "
        "revision d9e99b07). The size metric is the geometric mean of the two counts. `Size vs krn` is the geomean "
        "of the per-example ratio to krn over the examples "
        f"both have: from {SIZE_TIE[0]:.2f} to {SIZE_TIE[1]:.2f} is a tie, below is shorter, above is longer. Size "
        "is compared among kernel languages only; a library's counts stay in parentheses.",
        "- **Order**: kernel languages before library references; within a kind, by the geomean speed over the "
        "reference on the GPU lines, then on the CPU lines, highest first, and a tuned variant after its base. krn "
        "is not moved up.",
        "- **Best known**: the fastest `correct` row of any language but krn's own routes (krn, its variants and "
        "`krn_library`), per example, tuned and library rows included. **krn vs best known** is krn's median over "
        f"it: below 1, krn is faster, and within {TIE:.0%} of 1 is a tie. Each group names its examples.",
        "- **Variant** names the base of an autotuned or compiled variant, which sits under its base. **Gold on** "
        "names the platform, and the number of examples, on which the language is the planned gold standard, from "
        "`gold.toml`.",
        "- **Marks and flags**: `⚑` on a krn cell measured on an earlier source of its file. `⚠ n` after a cell "
        "counts the examples whose largest run has a cause: " + ", ".join(CAUSES) + ". The ⚠ links to the hardware "
        "page of its line, where each cause is named under Causes by language. `~` appears on the layer pages only, "
        "on one run's median that the protocol marked unstable (spread above 5 percent).",
        "- **Runs**: every count of runs, every single-run mark and every dispute counts only the runs of the file's "
        "current source (the source hash the census counted). Records of an older source are not counted, and a cell "
        "with a run of the current source reads from that run alone.",
        "- **Launch-bound (host latency)**: the small size class, where one synchronized call is mostly dispatch; its "
        "rows are labelled so, and no speed or fraction statement uses them. A cell with only small-size evidence "
        "reads `launch-bound (host latency)` in place of its speed.",
        "- **Child clock, not ranked**: Mojo and Julia time each call inside their own child process. The figures are "
        "shown and checked, but they are not ranked, not in the best known row, and not in the krn comparison.",
        "- **Missing figures**: `no peak`, `no reference` and `no correct row` name the figure a row lacks; `no "
        "shared count` names a language with no size counted over both sides.",
    ]
