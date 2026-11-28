"""One example on every hardware line: each language's figures at the size class of its speedup, the wins of each
slot, the profile windows, and the code sizes of its versions with the token gap to krn."""

from collections.abc import Callable, Sequence

from ...languages import Kind
from ...placement import RanOn
from ..markdown import NOT_RUN, table
from ..model import (
    KRN,
    LAUNCH_BOUND,
    REFERENCES,
    Benchmarks,
    Count,
    Hardware,
    Measurement,
    base_of,
    size_of,
    verified_ratio,
)
from ..ranks import Pair, Win, language_order, wins
from .common import (
    LAUNCH_BOUND_TEXT,
    LAUNCH_SENTENCE,
    NO_PEAK,
    NO_REFERENCE,
    NO_VALUE,
    NOT_COMPARED,
    header,
    link,
    milliseconds,
    percent,
    run_notes,
    size_band,
    size_label,
    status_text,
    variant_of,
    vendor_name,
    x,
)

LAUNCH_BOUND_GAP = 0.3
UNFUSED_KERNELS = 3
TOP_KERNEL_CHARS = 40
NO_RIVAL = "no correct rival"
NO_KERNEL = "no correct kernel"
NO_PLANNED = "none planned"
NO_PAIR = "no correct pair"
NOT_PROFILED = "no profile recorded; run with --bench-profile"
EXAMPLE_LEAD = (
    "Each cell reads the record at the size class of the language's speedup: its median, the speedup over the "
    "reference route at that size class, its fraction of speed of light, and its status. A library is a reference, not "
    "a size competitor, and its counts stay in parentheses. " + LAUNCH_SENTENCE
)
WINS_LEAD = (
    "Margins are ratios of medians, above 1 when the winner is faster. Best known is the fastest correct row of any "
    "other language in the slot, and krn vs best known is krn's median over it (1.00 is a tie, 2.00 is twice as slow). "
    "The planned gold standard comes from `gold.toml`; the flag says when the measured best is another language, which "
    "is a finding."
)
PROFILE_LEAD = (
    "Capture is a separate run after the timed measurement and is never part of its timing. Apple GPUs have no "
    "activity API for foreign frameworks such as torch, so those rows give that reason instead of numbers."
)
TOKENS_LEAD = (
    "Counts of the minimized source of each version file: kernel and whole implementation, by DeepSeek V4.1 and Kimi "
    "K3.1. The size metric is their geometric mean. Library counts are in parentheses and the token gap counts kernel "
    "languages only."
)
_TOKEN_FIELDS: tuple[Callable[[Count], float | None], ...] = (
    lambda count: count.lines_kernel,
    lambda count: count.lines_implementation,
    lambda count: count.deepseek_kernel,
    lambda count: count.kimi_kernel,
    lambda count: count.deepseek_implementation,
    lambda count: count.kimi_implementation,
)


def example_page(bench: Benchmarks, example: str, found: Sequence[Pair]) -> str:
    languages = [language for language in language_order(bench, found) if bench.written(example, language)]
    columns = [
        "Language",
        "Kind",
        "Variant",
        "Lines",
        "Tokens DeepSeek V4.1",
        "Tokens Kimi K3.1",
        "Size vs krn",
        *[f"{hw.label} ({vendor_name(hw.vendor)})" for hw in bench.hardware],
    ]
    rows = [_row(bench, example, language) for language in languages]
    lead = [f"{bench.labels[example]}.", EXAMPLE_LEAD, _layers()]
    out = header(example, lead)
    out += ["## Languages", "", *table(columns, {3, 4, 5}, rows), ""]
    out += ["## Wins", "", WINS_LEAD, "", *_gold_lines(bench, example), "", *_wins_table(bench, example), ""]
    out += ["## Profile", "", *_profile_lines(bench, example), ""]
    out += ["## Tokens", "", TOKENS_LEAD, "", *_tokens_table(bench, example, languages), "", _gap(bench, example), ""]
    return "\n".join(out) + "\n"


def _layers() -> str:
    return "Layers: [headline](../index.md), [raw records](../records.md), [compatibility](../compatibility.md)."


def _row(bench: Benchmarks, example: str, language: str) -> list[str]:
    count = bench.count(example, language)
    library = bench.kinds[language] is Kind.LIBRARY
    name = link(language, f"../languages/{language}.md")
    return [
        f"↳ {name}" if base_of(language) != language else name,
        "library (reference)" if library else "kernel",
        _variant(bench, example, language),
        _count(None if count is None else count.lines_implementation, library),
        _count(None if count is None else count.deepseek_implementation, library),
        _count(None if count is None else count.kimi_implementation, library),
        _size_text(bench, example, language, library),
        *[_cell(bench, example, language, hw) for hw in bench.hardware],
    ]


def _variant(bench: Benchmarks, example: str, language: str) -> str:
    """The variant of a language and the platforms on which it is this example's planned gold standard."""
    gold = [f"gold on {vendor_name(platform)}" for platform in bench.gold.platforms(example, language)]
    return "; ".join([variant_of(language), *gold])


def _count(number: float | None, library: bool) -> str:
    if number is None:
        return NOT_RUN
    text = f"{number:,.0f}"
    return f"({text})" if library else text


def _size_text(bench: Benchmarks, example: str, language: str, library: bool) -> str:
    if library:
        return NOT_COMPARED
    ratio = bench.size_ratio(example, language)
    if ratio is None:
        return NOT_RUN
    return "krn itself" if language == KRN else f"{ratio:.2f} times krn's size ({size_band(ratio)})"


def _judged(bench: Benchmarks, example: str, language: str, hw: Hardware) -> Measurement | None:
    """The record a cell shows: the one at the size class of the language's speedup, else its largest correct record,
    else its largest record on the line."""
    if (speed := bench.speedup_of(hw.host, example, language, hw.ran_on)) is not None:
        return bench.cell(hw.host, example, speed.size, language, hw.ran_on)
    versions = [m for m in bench.versions(example, language) if m.host == hw.host and m.line is hw.ran_on]
    if not versions:
        return None
    verified = [m for m in versions if m.verified]
    return max(verified or versions, key=lambda m: size_of(m.size_class))


def _cell(bench: Benchmarks, example: str, language: str, hw: Hardware) -> str:
    version = _judged(bench, example, language, hw)
    if version is None:
        return NOT_RUN
    if version.ns is None:
        return status_text(version)
    median = f"{milliseconds(version.ns)} ms ({version.size_class})" + ("" if not version.unstable else " ~")
    median += " ⚑" if version.language == "krn" and bench.stale(version) else ""
    if not version.verified:
        return f"{median} · {status_text(version)}"
    reference = bench.cell(hw.host, example, version.size_class, REFERENCES[hw.ran_on], hw.ran_on)
    speed = verified_ratio(reference, version)
    if version.size_class == LAUNCH_BOUND:
        speed_text = LAUNCH_BOUND_TEXT
    else:
        speed_text = NO_REFERENCE if speed is None else x(speed)
    sol = f"{NO_PEAK}: {version.sol_reason}" if version.sol_fraction is None else percent(version.sol_fraction)
    return f"{median} · {speed_text} · {sol} ({version.unit}) · correct{run_notes(version)}"


def _label(bench: Benchmarks, host: str, ran_on: RanOn) -> str:
    return next(hw.label for hw in bench.hardware if hw.host == host and hw.ran_on is ran_on)


def _gold_lines(bench: Benchmarks, example: str) -> list[str]:
    """The gold standard of each platform of an example, with the reason the study gives."""
    platforms = bench.gold.entries.get(example, {})
    if not platforms:
        return ["Planned gold standard: none recorded for this example in `gold.toml`."]
    return [
        f"- Planned gold standard on {platform}: {entry.language}. {entry.reason}."
        for platform, entry in platforms.items()
    ]


def _wins_table(bench: Benchmarks, example: str) -> list[str]:
    columns = [
        "Hardware",
        "Size class",
        "Best known",
        "Planned gold",
        "Measured best is planned gold",
        "Fastest correct kernel",
        "Margin over runner-up",
        "Margin over reference",
        "krn vs best known",
        "krn vs planned gold",
    ]
    rows = [_win_row(bench, win) for win in wins(bench, example)]
    return table(columns, {6, 7, 8, 9}, rows)


def _win_row(bench: Benchmarks, win: Win) -> list[str]:
    winner = win.winner
    if winner is None:
        margin = NO_VALUE
    elif win.margin is None:
        margin = "no runner-up"
    else:
        margin = x(win.margin)
    row = [
        _label(bench, win.host, win.ran_on),
        size_label(win.size),
        NO_RIVAL if win.best is None else win.best.language,
        win.gold or NO_PLANNED,
        _gold_flag(win),
        NO_KERNEL if winner is None else winner.language,
        margin,
        NO_PAIR if win.over_reference is None else x(win.over_reference),
        _versus_best(win),
        _versus_planned(win),
    ]
    if win.size == LAUNCH_BOUND:
        row[6:] = [LAUNCH_BOUND_TEXT] * 4
    return row


def _gold_flag(win: Win) -> str:
    """Whether the measured best known row is the planned gold standard, and which language beat it when it is not."""
    if win.gold is None:
        return NO_PLANNED
    if win.best is None:
        return NO_RIVAL
    return "yes" if win.best.language == win.gold else f"no, measured best is {win.best.language}"


def _versus_best(win: Win) -> str:
    if win.best is None:
        return NO_RIVAL
    return "no correct krn" if win.krn_vs_best is None else f"{win.krn_vs_best:.2f}"


def _versus_planned(win: Win) -> str:
    if win.gold is None:
        return NO_PLANNED
    if win.planned is None:
        return NOT_RUN
    return NO_PAIR if win.krn_vs_gold is None else f"{win.krn_vs_gold:.2f}"


def _profile_lines(bench: Benchmarks, example: str) -> list[str]:
    """The profile rows of an example, one per profiled version on each line and size class. A problem counts as
    single-kernel where its fewest launches on a line and size class is one."""
    measured = [m for m in bench.measurements if m.example == example and m.profiled]
    if not measured:
        return [NOT_PROFILED]
    fewest: dict[tuple[str, RanOn, str], int] = {}
    for m in measured:
        if m.profile_kernels is not None:
            key = m.host, m.line, m.size_class
            fewest[key] = min(fewest.get(key, m.profile_kernels), m.profile_kernels)
    columns = [
        "Hardware",
        "Size class",
        "Language",
        "Kernels",
        "GPU ms",
        "Wall ms",
        "Host gap",
        "Top kernel",
        "Bound",
        "GB/s",
        "TFLOP/s",
        "Notes",
    ]
    rows = [_profile_row(bench, m, single=fewest.get((m.host, m.line, m.size_class)) == 1) for m in measured]
    return [PROFILE_LEAD, "", *table(columns, {3, 4, 5, 6, 9, 10}, rows)]


def _profile_row(bench: Benchmarks, m: Measurement, *, single: bool) -> list[str]:
    return [
        _label(bench, m.host, m.line),
        m.size_class,
        m.language,
        _formatted(m.profile_kernels, ",.0f"),
        _formatted(m.profile_gpu_ms, ",.4f"),
        _formatted(m.profile_wall_ms, ",.4f"),
        NO_VALUE if m.profile_gap is None else percent(m.profile_gap),
        _top_kernel(m),
        m.profile_bound or NO_VALUE,
        _formatted(m.profile_achieved_gb_s, ",.2f"),
        _formatted(m.profile_achieved_tflop_s, ".3g"),
        _profile_notes(m, single=single),
    ]


def _formatted(number: float | None, spec: str) -> str:
    return NO_VALUE if number is None else format(number, spec)


def _top_kernel(m: Measurement) -> str:
    if m.profile_top_kernel is None:
        return NO_VALUE
    return f"{m.profile_top_kernel[:TOP_KERNEL_CHARS]} ({_formatted(m.profile_top_ms, ',.4f')} ms)"


def _profile_notes(m: Measurement, *, single: bool) -> str:
    """A version is launch-bound above the gap limit, and unfused when its problem is single-kernel and it launches more
    kernels than the limit. A window that is unavailable gives its reason."""
    notes: list[str] = []
    if m.profile_gap is not None and m.profile_gap > LAUNCH_BOUND_GAP:
        notes.append("launch-bound")
    if single and m.profile_kernels is not None and m.profile_kernels > UNFUSED_KERNELS:
        notes.append("unfused")
    if m.profile_unavailable is not None:
        notes.append(m.profile_unavailable)
    return "; ".join(notes) or NO_VALUE


def _tokens_table(bench: Benchmarks, example: str, languages: Sequence[str]) -> list[str]:
    columns = [
        "Language",
        "Kind",
        "Lines, kernel",
        "Lines, implementation",
        "Tokens DeepSeek, kernel",
        "Tokens Kimi, kernel",
        "Tokens DeepSeek, implementation",
        "Tokens Kimi, implementation",
        "Size vs krn, implementation",
    ]
    rows = []
    for language in languages:
        count = bench.count(example, language)
        library = bench.kinds[language] is Kind.LIBRARY
        rows.append(
            [
                language,
                "library (reference)" if library else "kernel",
                *[_count(None if count is None else pick(count), library) for pick in _TOKEN_FIELDS],
                _size_text(bench, example, language, library),
            ]
        )
    return table(columns, {2, 3, 4, 5, 6, 7}, rows)


def _gap(bench: Benchmarks, example: str) -> str:
    """Whether krn has the fewest implementation tokens among the example's base kernel languages, and by how many it
    trails the shortest other base kernel. A variant (`variant_of`) and a library are never a rival."""
    counts: dict[str, float] = {}
    for language in bench.base_kernels:
        count = bench.count(example, language)
        if count is not None and count.tokens_implementation is not None:
            counts[language] = count.tokens_implementation
    if KRN not in counts:
        return "Token gap: krn has no implementation token count for this example."
    krn = counts[KRN]
    rivals = {language: size for language, size in counts.items() if language != KRN}
    if not rivals:
        return f"Token gap: no kernel competitor yet, and krn has {krn:.1f} implementation tokens."
    rival, shortest = min(rivals.items(), key=lambda pair: pair[1])
    if krn <= shortest:
        return f"Token gap: krn is the shortest kernel, {krn:.1f} tokens against {shortest:.1f} for {rival}."
    return f"Token gap: krn trails {rival} by {krn - shortest:.1f} tokens ({krn:.1f} against {shortest:.1f})."
