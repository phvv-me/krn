"""One hardware line: every record measured on it, one row each, with its median, the clock, temperature and throttle
the device showed around it, spread, achieved bandwidth, fraction of speed of light on its dtype's peak, status,
speedup over the reference route, and the file and time it came from."""

from collections import Counter

from ...placement import RanOn
from ..markdown import NOT_RUN, table
from ..model import LAUNCH_BOUND, REFERENCES, Benchmarks, Conditions, Hardware, Measurement, size_of, verified_ratio
from ..peaks import Peaks, PeakTable, Rate
from .common import (
    CAUSES,
    LAUNCH_BOUND_TEXT,
    LAUNCH_SENTENCE,
    NO_PEAK,
    NO_REFERENCE,
    NO_VALUE,
    STALE_MARK,
    UNSTABLE_MARK,
    causes_of,
    header,
    link,
    milliseconds,
    percent,
    size_label,
    span,
    spread_text,
    status_text,
    vendor_name,
    x,
)

COLUMNS = [
    "Example",
    "Language",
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
    "Measured (UTC)",
    "File",
]
NUMERIC = {3, 4, 5, 8, 9}
NO_CHECK = "no check"
NOT_RANKED = "not ranked (see the status)"
NO_THROTTLE = "none"


def hardware_page(bench: Benchmarks, hw: Hardware, peaks: PeakTable) -> str:
    rows = [m for m in bench.measurements if m.host == hw.host and m.line is hw.ran_on]
    device = "" if hw.device is None else f" Processor as the records name it: {hw.device}."
    peak = peaks.of(hw.machine, hw.ran_on) if hw.machine else None
    lead = [
        f"Machine `{hw.host}`, vendor {vendor_name(hw.vendor)} (this line's own vendor), "
        f"arch {hw.arch or NOT_RUN}.{device} Host GPU: {hw.gpu or 'none'}. Host CPU: {hw.cpu or NOT_RUN}.",
        f"Reference route: {_route(hw.ran_on)}. A speedup is the reference's median over the row's at the same size "
        "class, shown only where both are checked. A row is checked when its size class passed against the reference "
        "and the protocol did not reject it. `~` marks a run the protocol found unstable (spread above 5 percent); `⚑` "
        "marks a krn cell measured on an earlier source of its file.",
        LAUNCH_SENTENCE,
        f"Peaks: {_peaks_text(peak)}.",
        f"{len(rows)} records, measured {span(m.measured_at for m in rows)}, size classes "
        f"{', '.join(sorted({m.size_class for m in rows}, key=size_of))}, from the files "
        f"{', '.join(sorted({m.stem for m in rows}))}.",
        "Layers: [headline](../index.md), [compatibility](../compatibility.md), [raw records](../records.md).",
    ]
    body = [
        [
            link(m.example, f"../examples/{m.example}.md") + marks(bench, m),
            link(m.language, f"../languages/{m.language}.md"),
            *record_cells(bench, hw, m),
        ]
        for m in rows
    ]
    out = header(hw.label, lead)
    out += [*_causes_section(bench, hw), "## Records", "", *table(COLUMNS, NUMERIC, body), ""]
    return "\n".join(out) + "\n"


def _causes_section(bench: Benchmarks, hw: Hardware) -> list[str]:
    """The causes behind each headline ⚠ of this line: per language, the examples whose largest run has a cause, and the
    causes counted over them. The headline cell links here."""
    largest: dict[tuple[str, str], Measurement] = {}
    for m in bench.measurements:
        if m.host == hw.host and m.line is hw.ran_on:
            key = (m.example, m.language)
            if key not in largest or size_of(m.size_class) > size_of(largest[key].size_class):
                largest[key] = m
    rows = []
    for language in sorted({language for _, language in largest}):
        found = [causes_of(m) for (_, name), m in largest.items() if name == language]
        flagged = sum(bool(causes) for causes in found)
        if flagged:
            counts = Counter(cause for causes in found for cause in causes)
            rows.append(
                [link(language, f"../languages/{language}.md"), str(flagged), *[str(counts[c]) for c in CAUSES]]
            )
    lead = [
        f"Each row counts the examples of one language on this line whose largest run has a cause, and the causes "
        f"it has: {', '.join(CAUSES)}."
    ]
    if not rows:
        return ["## Causes by language", "", *lead, "", "No cell on this line has a cause.", ""]
    return [
        "## Causes by language",
        "",
        *lead,
        "",
        *table(["Language", "Examples flagged", *CAUSES], set(range(1, 2 + len(CAUSES))), rows),
        "",
    ]


def record_cells(bench: Benchmarks, hw: Hardware, version: Measurement) -> list[str]:
    """The figures of one record after its example and language: size class, median, the clock, temperature and throttle
    the device showed, spread, bandwidth, fraction of speed of light on its dtype's peak, status, speedup over the
    reference, when it was measured and its file."""
    reference = bench.cell(hw.host, version.example, version.size_class, REFERENCES[hw.ran_on], hw.ran_on)
    conditions = version.conditions
    return [
        size_label(version.size_class),
        median_text(version),
        _number_text(None if conditions is None else conditions.sm_mhz_median, 0),
        _number_text(None if conditions is None else conditions.temperature_c_median, 0),
        _throttle_text(conditions),
        spread_text(version),
        gbs_text(version),
        sol_text(version),
        status_text(version),
        speedup_text(version, reference),
        measured_text(version),
        version.stem,
    ]


def _number_text(number: float | None, digits: int) -> str:
    return NO_VALUE if number is None else f"{number:,.{digits}f}"


def _throttle_text(conditions: Conditions | None) -> str:
    """The NVML clock event reasons seen around the row: no value where the device gives none, `none` where it gives
    an empty list."""
    if conditions is None or conditions.throttle_reasons is None:
        return NO_VALUE
    return ", ".join(conditions.throttle_reasons) or NO_THROTTLE


def median_text(version: Measurement) -> str:
    if version.ns is None:
        return NO_VALUE
    return milliseconds(version.ns) + (f" {UNSTABLE_MARK}" if version.unstable else "")


def gbs_text(version: Measurement) -> str:
    if not version.verified or version.achieved_gb_s is None:
        return NO_VALUE
    return f"{version.achieved_gb_s:,.2f}"


def sol_text(version: Measurement) -> str:
    """The fraction of speed of light on the peak of the record's dtype, shown for a checked row only, and the reason
    when the device has no peak for that dtype."""
    if not version.verified:
        return NO_VALUE
    if version.sol_fraction is None:
        return f"{NO_PEAK}: {version.sol_reason}"
    return f"{percent(version.sol_fraction)} ({version.unit})"


def speedup_text(version: Measurement, reference: Measurement | None) -> str:
    if version.size_class == LAUNCH_BOUND and version.checked:
        return LAUNCH_BOUND_TEXT
    if version.verified:
        speed = verified_ratio(reference, version)
        return NO_REFERENCE if speed is None else x(speed)
    if version.status == "correct":
        return NOT_RANKED
    if version.status == "loose":
        return NOT_RANKED
    return NO_CHECK if version.status == "timed" else "-"


def measured_text(version: Measurement) -> str:
    return (version.measured_at or NOT_RUN).replace("T", " ")[:16]


def marks(bench: Benchmarks, version: Measurement) -> str:
    """The stale mark of a krn cell whose file has changed since it was measured."""
    return f" {STALE_MARK}" if version.language == "krn" and bench.stale(version) else ""


def _route(ran_on: RanOn) -> str:
    return "torch eager on the GPU" if ran_on is RanOn.GPU else "NumPy on the CPU"


def _peaks_text(peak: Peaks | None) -> str:
    if peak is None:
        return NO_PEAK
    rates = [f"fp32 {_rate(peak.rates['fp32'], 'TFLOP/s', 2)}"] if "fp32" in peak.rates else []
    rates += [
        f"{name} {_rate(rate, 'TOPS' if name.startswith('int') else 'TFLOP/s', 2)}"
        for name, rate in sorted(peak.rates.items())
        if name != "fp32"
    ]
    absent = [f"{name}: {reason}" for name, reason in sorted(peak.absent.items())]
    text = f"bandwidth {_rate(peak.bandwidth, 'GB/s', 1)}; " + "; ".join(rates)
    return text + (f". No rate for: {'; '.join(absent)}" if absent else "")


def _rate(rate: Rate, unit: str, digits: int) -> str:
    text = f"{rate.value:,.{digits}f} {unit} ({rate.kind}, {rate.basis}, {link('source', rate.source)})"
    return f"{text}, derived: {rate.derivation}" if rate.derivation else text
