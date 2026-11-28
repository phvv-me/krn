"""The words, formats and links the pages share: the number formats, the size band, the status of a row and the reason
it did not pass, the variant of a language, the header of a page and the relative links between layers."""

import re
from collections import Counter
from collections.abc import Iterable, Sequence

from ..constants import CHILD_CLOCK
from ..markdown import GENERATED, NOT_RUN
from ..model import LAUNCH_BOUND, Benchmarks, Measurement, base_of, is_tuned

NO_VALUE = "no value"
NO_PEAK = "no peak"
NO_REFERENCE = "no reference"
NO_CORRECT = "no correct row"
NOT_COMPARED = "not compared (reference)"
LAUNCH_BOUND_TEXT = "launch-bound (host latency)"  # the small size class: one synchronized call is mostly dispatch
CHILD_TEXT = "child clock, not ranked"  # Mojo and Julia time inside their own child process
LAUNCH_SENTENCE = (
    "The ranking clock is the host wall time of one synchronized call, which includes dispatch, so the small size "
    "class is launch-bound (host latency) and the speed statements use the mid and kb classes."
)
SIZE_TIE = (0.90, 1.11)  # CONTRIBUTING rule 6: a size ratio inside this band is a tie
ABOVE_PEAK = "above the spec peak of its dtype: the ceiling in peaks.toml, or the work count, is the suspect"
STALE_MARK = "⚑"  # a krn cell measured on an earlier source of its file
UNSTABLE_MARK = "~"  # a run the protocol marked unstable (spread above 5 percent): kept, marked
FLAG = f"({ABOVE_PEAK})"
MESSAGE_LIMIT = 80
VENDOR_NAMES = {"nv": "NVIDIA", "apple": "Apple", "amd": "AMD", "intel": "Intel"}
REASONS = (
    (r"is not installed", "not installed"),
    (r"has no Python \d[\d.]* wheel", "no wheel for this Python"),
    (r"has no rule for", "no lowering rule"),
    (r"out.of.memory", "out of memory"),
    (r"NoConfigFound", "no working autotune config"),
    (r"no activity collector", "no profiler activity"),
    (r"the child \[", "child process failed"),
    (r"needs (a|an) (CUDA|NVIDIA)", "needs hardware this device lacks"),
    (r"MPS has no", "no such dtype on MPS"),
)


def x(number: float) -> str:
    return f"{number:.2f}x"


def percent(fraction: float) -> str:
    """A fraction of speed of light as a percentage, flagged above 100 percent (a number above the spec peak)."""
    return f"{fraction * 100:,.1f}%" + (f" {FLAG}" if fraction > 1 else "")


def milliseconds(ns: float) -> str:
    return f"{ns / 1e6:,.4f}"


def size_band(ratio: float) -> str:
    """Whether a size ratio to krn is a tie, shorter or longer, by the CONTRIBUTING band."""
    low, high = SIZE_TIE
    return "tie" if low <= ratio <= high else ("shorter" if ratio < low else "longer")


def link(label: str, target: str) -> str:
    return f"[{label}]({target})"


def span(stamps: Iterable[str | None]) -> str:
    """The first and last day of a set of UTC times, as `YYYY-MM-DD`, or the one day they share."""
    days = sorted({stamp[:10] for stamp in stamps if stamp})
    if not days:
        return NOT_RUN
    return days[0] if len(days) == 1 else f"{days[0]} to {days[-1]}"


def vendor_name(vendor: str) -> str:
    """The name of a vendor key (`nv`, `apple`, `amd`, `intel`) as the prose spells it."""
    return VENDOR_NAMES.get(vendor, vendor)


def variant_of(language: str) -> str:
    """`variant of <base>` for a variant the registry names, `tuned` for an autotuned one, and `untuned` otherwise."""
    flags = [f"variant of {base_of(language)}"] if base_of(language) != language else []
    flags += ["tuned"] if is_tuned(language) else []
    return "; ".join(flags) or "untuned"


def gold_of(bench: Benchmarks, language: str) -> str:
    """The platforms on which a language is the planned gold standard, with the examples counted per platform."""
    gold = Counter(platform for example in bench.examples for platform in bench.gold.platforms(example, language))
    return ", ".join(f"{vendor_name(platform)} {gold[platform]}" for platform in sorted(gold)) or "none"


def reason(status: str, error: str | None) -> str:
    """Why a row did not pass, in the cause the report names: a package the environment lacks, a toolchain with no
    wheel for this Python, an operation with no lowering rule, memory, a timeout, or the last line of its own error."""
    text = error or ""
    for pattern, label in REASONS:
        if re.search(pattern, text, re.IGNORECASE):
            return label
    if status == "timeout":
        return f"timeout ({text.removeprefix('exceeded ')})" if text else "timeout"
    message = [line.strip() for line in text.splitlines() if line.strip()]
    return message[-1][:MESSAGE_LIMIT] if message else "no reason recorded"


def status_text(version: Measurement) -> str:
    """The verdict of a version's record, with the notes on its other runs."""
    return _verdict(version) + run_notes(version)


def run_notes(version: Measurement) -> str:
    """The notes a timed row carries about its runs: that it is a single run, and each run that did not time it, with
    its status and reason. Empty for a row with no timing."""
    if version.ns is None:
        return ""
    notes = ["single run"] if version.runs == 1 else []
    if version.failures:
        causes = "; ".join(dict.fromkeys(failure_text(status, error) for status, error in version.failures))
        notes.append(f"another run did not time it: {causes}")
    return f" ({', '.join(notes)})" if notes else ""


def failure_text(status: str, error: str | None) -> str:
    """A status with its cause, named once: `failed: out of memory`, `timeout (120 s)`."""
    cause = reason(status, error)
    return cause if cause.startswith(status) else f"{status}: {cause}"


FLAG_MARK = "⚠"  # a headline cell's count of the examples whose largest run has a cause
CAUSES_ANCHOR = "causes-by-language"  # the heading of the causes table on each hardware page
CAUSES = ("disputed", "rejected by drift", "unstable", "single run", "timed without a check", "failed in a run")
FAILED = ("failed", "timeout")


def causes_of(row: Measurement) -> tuple[str, ...]:
    """The causes that flag a row's run in the headline: same-source runs disputed, a run rejected by drift, a run the
    protocol marked unstable, a single timed run, a timed row with no check, or a run that failed (the row's own or
    another run of the same source)."""
    found = []
    if row.disputed_ns is not None:
        found.append("disputed")
    if row.drifted:
        found.append("rejected by drift")
    if row.unstable:
        found.append("unstable")
    if row.ns is not None and row.runs == 1:
        found.append("single run")
    if row.status == "timed":
        found.append("timed without a check")
    if row.status == "loose":
        found.append("outside the agreement bound")
    if row.status in FAILED or any(status in FAILED for status, _ in row.failures):
        found.append("failed in a run")
    return tuple(found)


def _verdict(version: Measurement) -> str:
    """The status of a version's record in words: `rejected` or `disputed` for a checked row the rules set aside,
    `child clock, not ranked` for a child-clock row, `correct`, `timed, no check`, or the status with its cause."""
    if version.status == "correct" and version.drifted:
        drift = "" if version.drift is None else f" {version.drift:.3f}"
        return f"rejected: drift{drift} outside the protocol band"
    if version.status == "correct" and version.disputed_ns is not None:
        values = " vs ".join(f"{ns / 1e6:,.4f} ms" for ns in version.disputed_ns)
        return f"disputed: same-source runs {values}"
    if version.status == "correct" and version.clock == CHILD_CLOCK:
        return CHILD_TEXT
    if version.status == "correct":
        return "correct"
    if version.status == "timed":
        return "timed, no check"
    if version.status == "loose":
        return "loose: checked, and outside the example's agreement bound"
    return failure_text(version.status, version.error)


def spread_text(version: Measurement) -> str:
    """The spread of a timed row: p10 to p90 as a percentage of the median, the relative spread the protocol reports
    as `rcv`, and the drift, with the unstable mark when the protocol set it."""
    if version.median_ns is None:
        return NO_VALUE
    parts = []
    if version.p10_ns is not None and version.p90_ns is not None:
        parts.append(f"{(version.p90_ns - version.p10_ns) / version.median_ns * 100:,.2f}% p10 to p90")
    if version.rcv is not None:
        parts.append(f"rcv {version.rcv * 100:,.2f}%")
    if version.drift is not None:
        parts.append(f"drift {version.drift:.3f}")
    text = ", ".join(parts) or NO_VALUE
    return f"{text} {UNSTABLE_MARK} unstable" if version.unstable else text


def size_label(size: str) -> str:
    """A size class as a page names it: the launch-bound class says so, the others are their own name."""
    return f"{size}, {LAUNCH_BOUND_TEXT}" if size == LAUNCH_BOUND else size


def left_out(bench: Benchmarks) -> str:
    """What the tables leave out of the lake's records, counted, so a reader can see what is not in the figures."""
    intake = bench.intake
    child = sum(m.clock == CHILD_CLOCK for m in bench.measurements)
    return (
        f"Left out: {intake.dropped} bench files on disk that the lake does not hold, {intake.undated} run records "
        f"written without a time, {intake.clock_rejected} timed run records on a clock other than the host's (a legacy "
        f"device clock, or none), and {len(bench.orphans)} run records of a version the census does not count. {child} "
        "child-clock rows (Mojo, Julia) are shown and not ranked."
    )


def header(title: str, lead: Sequence[str]) -> list[str]:
    """The title, the generated-page line and the lead paragraphs of a page."""
    return [f"# {title}", "", GENERATED, "", *[paragraph for paragraph in lead if paragraph], ""]
