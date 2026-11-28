"""The compatibility matrix: for each hardware line, which language runs which example, with the state of its record
and the reason a row did not pass, in the cause the records name."""

import re
from collections import Counter
from collections.abc import Sequence

from ..._values import value
from ...languages import Kind
from ..facts import Family, Target
from ..markdown import table
from ..model import KRN, Benchmarks, Hardware, Measurement, size_of
from .common import header, link, reason, status_text, vendor_name
from .headline import absent_reason

NOT_WRITTEN = "not written"
NOT_RUN_STATE = "not run"
LEAD = (
    "Which example and language work on which hardware line. A cell is `correct` where the language passes at some "
    "size class (with the size class where its largest one did not), otherwise the state of its record at its largest "
    "size class, with the reason. `not written` means the examples hold no version of the language. `not run` gives "
    "its reason: `no CPU backend` (krn has no CPU route), `not for this device` (the language targets another device "
    "for the vendor), `version never run` (no line ran it), or `no record on this line`. `rejected` and `disputed` are "
    "checked rows the rules set aside. The same states are in benchmarks.json under `compatibility`."
)


@value
class State:
    """The state of one language on one example on one hardware line: `correct`, `timed`, `failed`, `unsupported`,
    `skipped`, `timeout`, `rejected`, `disputed`, `not run` or `not written`, and the reason a row did not pass or a
    correct one is partial."""

    example: str
    language: str
    hardware: str
    state: str
    reason: str


def compatibility(bench: Benchmarks, languages: Sequence[str]) -> list[State]:
    return [
        _state(bench, hw, example, language)
        for hw in bench.hardware
        for language in languages
        for example in bench.examples
    ]


def compatibility_page(
    bench: Benchmarks,
    states: Sequence[State],
    languages: Sequence[str],
    targets: Sequence[Target],
    families: Sequence[Family],
) -> str:
    out = header("Compatibility", [LEAD, _layers()])
    out += _target_sections(bench, targets, families)
    columns = ["Language", "Kind", *[_short(example) for example in bench.examples]]
    by_key = {(state.hardware, state.language, state.example): state for state in states}
    for hw in bench.hardware:
        rows = [
            [
                link(language, f"languages/{language}.md"),
                "library (reference)" if bench.kinds[language] is Kind.LIBRARY else "kernel",
                *[_cell(by_key[hw.slug, language, example]) for example in bench.examples],
            ]
            for language in languages
        ]
        machine = link(hw.slug, f"hardware/{hw.slug}.md")
        out += [f"## {hw.label} ({vendor_name(hw.vendor)})", "", f"Machine page: {machine}.", ""]
        out += [*table(columns, set(), rows), ""]
    out += ["## Reasons", "", *table(["State", "Reason", "Cells"], set(), _reason_rows(states)), ""]
    out += [
        "## Examples",
        "",
        *[f"- {_short(example)}: {link(example, f'examples/{example}.md')}" for example in bench.examples],
    ]
    return "\n".join(out) + "\n"


def _state(bench: Benchmarks, hw: Hardware, example: str, language: str) -> State:
    def of(state: str, text: str = "") -> State:
        return State(example=example, language=language, hardware=hw.slug, state=state, reason=text)

    if not bench.written(example, language):
        return of(NOT_WRITTEN)
    versions = [m for m in bench.versions(example, language) if m.host == hw.host and m.line is hw.ran_on]
    if not versions:
        return of(NOT_RUN_STATE, absent_reason(bench, hw, language, [example]))
    return of(*_judge(versions))


def _judge(versions: Sequence[Measurement]) -> tuple[str, str]:
    """The state and reason of a version's records: `correct` when some size class is verified, else the state of
    the largest size class with its cause. A checked row the rules set aside is `rejected` or `disputed`, never
    `correct`."""
    largest = max(versions, key=lambda m: size_of(m.size_class))
    if any(m.verified for m in versions):
        return "correct", "" if largest.verified else f"largest size class {largest.size_class}: {status_text(largest)}"
    if largest.status == "timed":
        return "timed", "no oracle at this size class"
    if largest.status == "correct":
        return ("disputed" if largest.disputed_ns is not None else "rejected"), status_text(largest)
    return largest.status, reason(largest.status, largest.error)


def _has(target: Target | None, feature: str) -> str:
    if target is None:
        return "-"
    return "yes" if feature in target.features else "no"


def _target_state(bench: Benchmarks, arch: str, example: str) -> State:
    """krn's state on a target: its records with that architecture, judged as a hardware line is."""
    versions = [m for m in bench.versions(example, KRN) if m.arch == arch]
    if not versions:
        return State(
            example=example, language=KRN, hardware=arch, state=NOT_RUN_STATE, reason="no record on this target"
        )
    state, text = _judge(versions)
    return State(example=example, language=KRN, hardware=arch, state=state, reason=text)


def _cell(state: State) -> str:
    if state.state == "correct":
        return f"correct ({state.reason})" if state.reason else "correct"
    if not state.reason or state.reason.startswith(state.state):
        return state.reason or state.state
    return f"{state.state}: {state.reason}"


def _reason_rows(states: Sequence[State]) -> list[list[str]]:
    """The reasons the states give, with each figure replaced by `n` and the state word dropped, counted per state."""
    counts = Counter((state.state, _generic(state)) for state in states if state.state not in ("correct", NOT_WRITTEN))
    return [[state, text or "-", str(count)] for (state, text), count in sorted(counts.items())]


def _generic(state: State) -> str:
    return re.sub(r"\d[\d.,]*", "n", state.reason.removeprefix(f"{state.state}: "))


def _short(example: str) -> str:
    parts = example.split("_")
    return "_".join(parts[:2]) if len(parts) > 1 and parts[1].isdigit() else parts[0]


def _layers() -> str:
    return "Layers: [headline](index.md), [raw records](records.md), one page per [hardware line](hardware/)."


def _target_sections(bench: Benchmarks, targets: Sequence[Target], families: Sequence[Family]) -> list[str]:
    """The target layer, generated from krn's target facts and the records: the facts of every target, krn's state on
    each target for every example, and the maturity of each feature family from docs/maturity.md."""
    facts = [
        [
            target.arch,
            target.vendor,
            str(target.warp_size),
            f"{target.shared_bytes / 1024:,.0f}",
            ", ".join(sorted(target.storage)) or "-",
            ", ".join(sorted(target.mma)) or "-",
        ]
        for target in targets
    ]
    by_arch = {target.arch: target for target in targets}
    known = {m.arch for m in bench.measurements if m.language == KRN}
    unregistered = sorted(arch for arch in known if arch not in by_arch and arch)
    features = sorted(set().union(*(target.features for target in targets)))
    columns = ["Target", *features, *[_short(example) for example in bench.examples]]
    rows = [
        [
            arch,
            *[_has(by_arch.get(arch), feature) for feature in features],
            *[_cell(_target_state(bench, arch, example)) for example in bench.examples],
        ]
        for arch in [*by_arch, *unregistered]
    ]
    lines = [
        "## Targets",
        "",
        "The target facts are krn's tables in `src/krn/facts/targets.py`, exported as data by `krn-report-targets`. "
        "The facts have no sparse tensor-core feature, so 2:4 sparse is not a row.",
        "",
        *table(["Target", "Vendor", "Warp", "Shared (KiB)", "Storage formats", "Matrix formats"], set(), facts),
        "",
        "krn's state on each target: one column per feature of the facts (yes, no, or `-` for an arch the facts do not "
        "register), then one per example. A record's arch names its target.",
        "",
        *table(columns, set(), rows),
        "",
        "## Maturity by feature family",
        "",
        "Parsed from `docs/maturity.md` in the krn repository: each family's level for the release and what is pending "
        "on which target.",
        "",
        *table(
            ["Family", "Level", "Pending or not executed"], set(), [[f.family, f.level, f.pending] for f in families]
        ),
        "",
    ]
    return lines
