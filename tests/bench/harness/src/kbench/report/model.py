"""The records the pages read: one measurement per machine, hardware line, example, size class and language,
each with its speed of light against its example's dtype, and the census's size of each version file. Of two
records of one slot the record with a placement wins, then the later `measured_at`; two same-source runs that
differ by more than 10 percent are disputed, and a row whose drift leaves [0.97, 1.03] is rejected. A ratio is
always taken between two timings on one device, against that device's reference route: torch eager on a GPU,
NumPy on a CPU.
"""

import json
import math
import tomllib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path

from .. import languages
from .._values import value
from ..languages import Kind
from ..placement import RanOn
from .constants import HOST_CLOCK
from .gold import GoldTable
from .peaks import Peaks, PeakTable

KRN = "krn"
REFERENCES = {RanOn.GPU: "torch", RanOn.CPU: "numpy"}
SIZES = ("small", "mid", "kb")
TIMED = frozenset({"correct", "loose", "timed"})
TUNED_NAMES = frozenset({"torch_compile"})
TUNED_SUFFIX = "_autotune"
DRIFT_BAND = (0.97, 1.03)  # the protocol's drift band: a run whose drift leaves it is rejected from speed and rank
DISPUTE_RATIO = (
    1.10  # two same-source runs of one device that differ by more than 10 percent are disputed, as agree.py has it
)
LAUNCH_BOUND = "small"  # the small size class is launch-bound: its wall time is dispatch, so no speed statement uses it
MACHINES = Path(__file__).with_name("machines.toml")
RAN_ON_NAMES = {RanOn.GPU: "GPU", RanOn.CPU: "CPU"}
UNAVAILABLE_CLASSES = (
    ("Cannot find the requested files", "tokenizer files are not in the offline cache"),
    ("No module named", "the tokenizers package is not installed"),
)


def base_of(language: str) -> str:
    """The language `language` is a variant of, as the registry's `variant_of` names it, and the language otherwise."""
    entry = languages.LANGUAGES.get(language)
    return language if entry is None or entry.variant_of is None else entry.variant_of


def is_tuned(language: str) -> bool:
    """Whether a language is an autotuned variant, by its name: `*_autotune`, and torch.compile."""
    return language in TUNED_NAMES or language.endswith(TUNED_SUFFIX)


def own_route(language: str) -> bool:
    """Whether a language is krn's own route: krn, its variants, and its library route (`krn_library`)."""
    return language == KRN or language.startswith("krn_") or base_of(language) == KRN


def geomean(numbers: Sequence[float]) -> float | None:
    """The geometric mean of positive numbers, None over none."""
    return math.exp(sum(math.log(number) for number in numbers) / len(numbers)) if numbers else None


def present[T](values: Iterable[T | None]) -> list[T]:
    return [item for item in values if item is not None]


@cache
def _hardware_names() -> dict[str, dict[str, str]]:
    """The chip or card of each machine's GPU and CPU, and the vendor of its CPU, from machines.toml."""
    return tomllib.loads(MACHINES.read_text())["hardware"]


def hardware_label(host: str, ran_on: RanOn) -> str:
    """The name of a hardware line in the tables, such as `RTX 4090 GPU` or `Core i9-13900K CPU`."""
    return f"{_hardware_names()[host][ran_on.value]} {RAN_ON_NAMES[ran_on]}"


@value
class Figure:
    """A figure of a row and the size class it was taken at."""

    size: str
    number: float


@value
class Conditions:
    """What the device showed around one row's samples, as the harness records it (`kbench.protocol.Conditions`). A
    field is None where the device gives none, and `throttle_reasons` is the NVML clock event reasons seen, if any."""

    thermal_ok: bool
    paused_s: float
    sm_mhz_median: float | None
    temperature_c_median: float | None
    power_limit_w_median: float | None
    throttle_reasons: tuple[str, ...] | None
    persistence_mode: bool | None
    low_power_mode: bool | None


@value
class Measurement:
    """One record of the bench plugin: a version of an example on one machine at one size class, and the device it ran
    on. `stem` is the file the record came from and `legacy` marks a record written before the `kind` field, whose kind
    the registry read. `unit` is the dtype its speed of light is taken against, `sol_ns` the speed of light on that
    dtype's peak (None with `sol_reason` why not), and `sol_fraction` that over the median of a timed row. `disputed_ns`
    holds the medians of same-source runs that disagree, when they do. `clock` is the clock that read the median, and
    `rejected` the harness's own verdict on the drift. `device_index` is the ordinal of the device the host timed on,
    and
    `conditions` what the device showed around the samples. The `profile_*` fields are the window that `--bench-profile`
    took after the timing, as `records.Row` names them."""

    host: str
    stem: str
    example: str
    kernelbench_level: int | None
    kernelbench_id: int | None
    machine: str
    vendor: str
    arch: str
    cpu: str | None
    device: str | None
    gpu: str | None
    ran_on: RanOn
    language: str
    kind: Kind
    legacy: bool
    size_class: str
    status: str
    error: str | None
    max_error: float | None
    max_ulp: float | None
    measured_at: str | None
    median_ns: float | None
    p10_ns: float | None
    p90_ns: float | None
    rcv: float | None
    drift: float | None
    stable: bool | None
    bytes: float | None
    flop: float | None
    unit: str
    sol_ns: float | None
    sol_reason: str | None
    sol_fraction: float | None
    achieved_gb_s: float | None
    achieved_tflop_s: float | None
    clock: str | None
    device_index: int | None
    rejected: bool | None
    conditions: Conditions | None
    profile_achieved_gb_s: float | None
    profile_achieved_tflop_s: float | None
    profile_bound: str | None
    profile_gap: float | None
    profile_gpu_ms: float | None
    profile_kernels: int | None
    profile_occupancy: float | None
    profile_regs: int | None
    profile_top_kernel: str | None
    profile_top_ms: float | None
    profile_unavailable: str | None
    profile_wall_ms: float | None
    tokens_kernel: float | None
    tokens_implementation: float | None
    tokens_zstd: int | None
    tokens_lexical: int | None
    tokens_unavailable: str | None
    source_sha256: str | None
    disputed_ns: tuple[float, ...] | None = None
    runs: int = 1
    failures: tuple[tuple[str, str | None], ...] = ()

    @property
    def ns(self) -> float | None:
        """The median of a version with a timing, which is a correct or a timed one."""
        return self.median_ns if self.status in TIMED else None

    @property
    def line(self) -> RanOn:
        """The device a record belongs to. A record with a placement belongs to where its call ran; a record with none
        (its call failed or was unsupported before it returned) belongs to the device its language expects on the
        machine, and its own status says why it did not run there."""
        if self.ran_on in REFERENCES:
            return self.ran_on
        return languages.get(self.language).expected_for(self.vendor)

    @property
    def profiled(self) -> bool:
        """Whether the row took a profile window, with its device time or the reason it has none."""
        return self.profile_gpu_ms is not None or self.profile_unavailable is not None

    @property
    def drifted(self) -> bool:
        """Whether the run's drift left the protocol's band, which rejects it from speed and rank: the harness's stored
        verdict when it wrote one, else the band itself."""
        if self.rejected is not None:
            return self.rejected
        return self.drift is not None and not DRIFT_BAND[0] <= self.drift <= DRIFT_BAND[1]

    @property
    def unstable(self) -> bool:
        """Whether the protocol marked the run unstable (its relative spread above 5 percent): kept, and marked."""
        return self.stable is False

    @property
    def checked(self) -> bool:
        """Whether the size class checked the output against the reference, and the run is neither rejected by drift
        nor disputed by a same-source run. A child-clock row can be checked and still never ranked."""
        return self.status == "correct" and not self.drifted and self.disputed_ns is None

    @property
    def verified(self) -> bool:
        """Whether a ranking may count the row: a checked verdict on the host clock."""
        return self.checked and self.clock == HOST_CLOCK


@value
class Count:
    """The size of one version file from the census, which counts with no run. The size metric is the geometric mean of
    the DeepSeek V4.1 and Kimi K3.1 counts of the implementation, and the other counts are kept beside it. `measured_at`
    is when the file was counted, and `source_sha256` is the file's bytes then. Only the newest census run counts: it
    is a snapshot of the examples as they stand, so a version file it no longer finds is not counted."""

    example: str
    kind: Kind
    language: str
    measured_at: str | None
    source_sha256: str | None
    tokens_implementation: float | None
    tokens_kernel: float | None
    deepseek_implementation: float | None
    deepseek_kernel: float | None
    kimi_implementation: float | None
    kimi_kernel: float | None
    lines_implementation: int | None
    lines_kernel: int | None


@value
class Intake:
    """What the tables leave out of the lake's records: the bench files on disk that the lake does not hold (`dropped`),
    the run records written without a time (`undated`), which lose every tie and so are not counted, and the timed run
    records on a clock other than the host's or the child's (`clock_rejected`), which are a legacy device clock or no
    clock at all and never reach a table. A run that did not time anything has no clock and is kept, with its reason."""

    dropped: int
    undated: int
    clock_rejected: int


@value
class Hardware:
    """One hardware line: the GPU or the CPU of a machine, where its calls ran. `vendor` is the line's own vendor (a CPU
    line names its CPU's vendor), `device` the device name its records give most often, `machine` the key its peaks are
    filed under, and `arch` the target the compiler named."""

    host: str
    ran_on: RanOn
    label: str
    machine: str | None
    device: str | None
    vendor: str
    arch: str | None
    cpu: str | None
    gpu: str | None

    @property
    def slug(self) -> str:
        """The name of the line's page: its machine and its kind of device, such as `silo-gpu`."""
        return line_slug(self.host, self.ran_on)


def line_slug(host: str, ran_on: RanOn) -> str:
    return f"{host}-{ran_on}"


def ratio(numerator: Measurement | None, denominator: Measurement | None) -> float | None:
    """The median of `numerator` over the median of `denominator`, when both have a timing on the same device."""
    if numerator is None or denominator is None or numerator.ran_on is not denominator.ran_on:
        return None
    if numerator.ns is None or denominator.ns is None:
        return None
    return numerator.ns / denominator.ns


def verified_ratio(numerator: Measurement | None, denominator: Measurement | None) -> float | None:
    """`ratio` when both are `correct` and neither is rejected or disputed, the only pairs a ranking counts."""
    if numerator is None or denominator is None or not (numerator.verified and denominator.verified):
        return None
    return ratio(numerator, denominator)


def fastest(versions: Iterable[Measurement]) -> list[Measurement]:
    """The versions fastest first, a version with no timing last."""
    return sorted(versions, key=lambda version: version.ns or math.inf)


def size_of(size: str) -> tuple[int, str]:
    """The order of size classes: the named classes smallest first, then the others by name."""
    return (SIZES.index(size), "") if size in SIZES else (len(SIZES), size)


class Benchmarks:
    """The records indexed for the pages: one measurement per machine, hardware line, example, size class and language
    (the preferred record of each), the census's size of each version file, the hardware lines and the gold standard."""

    def __init__(
        self, measurements: Iterable[Measurement], counts: Iterable[Count], gold: GoldTable, intake: Intake
    ) -> None:
        census = list(counts)
        newest = max((_recency(c) for c in census), default="")
        self.counted = {(c.example, c.language): c for c in census if _recency(c) == newest}
        found = list(measurements)
        current = [m for m in found if not self.counted or (m.example, m.language) in self.counted]
        self.orphans = [m for m in found if self.counted and (m.example, m.language) not in self.counted]
        sources = {key: count.source_sha256 for key, count in self.counted.items() if count.source_sha256}
        self.cells = _preferred(current, sources)
        self.measurements = sorted(self.cells.values(), key=_order)
        self.superseded = len(current) - len(self.cells)
        self.gold = gold
        self.intake = intake
        self.hosts = sorted({m.host for m in self.measurements})
        self.examples = sorted({m.example for m in self.measurements})
        self.kinds = {c.language: c.kind for c in self.counted.values()} | {
            m.language: m.kind for m in self.measurements
        }
        self.languages = sorted(self.kinds)
        self.kernels = [language for language in self.languages if self.kinds[language] is Kind.KERNEL]
        self.base_kernels = [language for language in self.kernels if base_of(language) == language]
        self.lanes = sorted({(m.host, m.line, m.language) for m in self.measurements})
        self.hardware = _hardware(self.measurements)
        self.labels = {m.example: _label(m) for m in self.measurements}
        self._versions: defaultdict[tuple[str, str], list[Measurement]] = defaultdict(list)
        for m in self.measurements:
            self._versions[m.example, m.language].append(m)

    def cell(self, host: str, example: str, size: str, language: str, ran_on: RanOn) -> Measurement | None:
        """The preferred record of a slot on one hardware line of a machine, None where the line has none."""
        return next(
            (
                m
                for m in self._versions.get((example, language), [])
                if m.host == host and m.size_class == size and m.line is ran_on
            ),
            None,
        )

    def versions(self, example: str, language: str) -> list[Measurement]:
        """Every record of a version of an example, on every hardware line and size class."""
        return self._versions.get((example, language), [])

    def recorded(self, host: str, example: str, size: str) -> list[Measurement]:
        """Every record of an example at one size class on a machine, in language order."""
        return [m for m in self.measurements if m.host == host and m.example == example and m.size_class == size]

    def sizes(self, host: str, example: str) -> list[str]:
        """The size classes an example ran at on a machine, smallest first."""
        found = {m.size_class for m in self.measurements if m.host == host and m.example == example}
        return sorted(found, key=size_of)

    def count(self, example: str, language: str) -> Count | None:
        """The census count of a version file, None where no census row names it."""
        return self.counted.get((example, language))

    def counts_of(self, language: str) -> list[Count]:
        return [count for (_, name), count in self.counted.items() if name == language]

    def written(self, example: str, language: str) -> bool:
        """Whether the examples hold a version of `language` for `example`, counted or recorded."""
        return (example, language) in self.counted or bool(self.versions(example, language))

    def stale(self, m: Measurement) -> bool:
        """Whether the file's bytes now differ from the bytes the record measured, when the census counted the file."""
        count = self.count(m.example, m.language)
        return count is not None and count.source_sha256 is not None and m.source_sha256 != count.source_sha256

    def size_ratio(self, example: str, language: str) -> float | None:
        """The size metric of a language over krn's on one example, None where either is not counted."""
        version, krn = self.count(example, language), self.count(example, KRN)
        if version is None or krn is None or version.tokens_implementation is None or krn.tokens_implementation is None:
            return None
        return version.tokens_implementation / krn.tokens_implementation

    def gold_language(self, host: str, example: str, ran_on: RanOn) -> str | None:
        """The planned gold standard of an example on a hardware line: the CPU route (NumPy) on a CPU line, and the
        platform's library on a GPU line; None where the study names none."""
        if ran_on is RanOn.CPU:
            return REFERENCES[RanOn.CPU]
        gold = self.gold.of(example, self.gpu_vendor(host))
        return None if gold is None else gold.language

    def gpu_vendor(self, host: str) -> str:
        return next(hw.vendor for hw in self.hardware if hw.host == host and hw.ran_on is RanOn.GPU)

    def speedup_of(self, host: str, example: str, language: str, ran_on: RanOn) -> Figure | None:
        """A language's speedup over the reference route of `ran_on`, at the largest size class where both are
        correct."""
        reference = REFERENCES[ran_on]
        return self._largest(
            host,
            example,
            lambda size: verified_ratio(
                self._slot(host, example, size, reference, ran_on), self._slot(host, example, size, language, ran_on)
            ),
        )

    def fraction_of(self, host: str, example: str, language: str, ran_on: RanOn) -> Figure | None:
        """A language's fraction of speed of light on `ran_on`, at the largest size class where it is correct."""
        return self._largest(host, example, lambda size: _fraction(self._slot(host, example, size, language, ran_on)))

    def known(self, host: str, example: str, size: str, ran_on: RanOn) -> Measurement | None:
        """The best known row of a slot on `ran_on`: the fastest `correct` row of any language but krn's own routes
        (krn, its variants and krn_library), tuned and library rows included; None where no such row is correct."""
        rivals = [
            version
            for version in self.recorded(host, example, size)
            if version.line is ran_on and not own_route(version.language) and version.verified
        ]
        ranked = fastest(rivals)
        return ranked[0] if ranked else None

    def known_speedup(self, host: str, example: str, ran_on: RanOn) -> Figure | None:
        """The best known row's speedup over the reference route of `ran_on`, at the largest size class where both
        are correct."""
        reference = REFERENCES[ran_on]
        return self._largest(
            host,
            example,
            lambda size: verified_ratio(
                self._slot(host, example, size, reference, ran_on), self.known(host, example, size, ran_on)
            ),
        )

    def known_fraction(self, host: str, example: str, ran_on: RanOn) -> Figure | None:
        """The best known row's fraction of speed of light on `ran_on`, at the largest size class where it is
        correct."""
        return self._largest(host, example, lambda size: _fraction(self.known(host, example, size, ran_on)))

    def krn_vs_gold(self, host: str, example: str, ran_on: RanOn) -> Figure | None:
        """krn's median over the planned gold standard's on `ran_on`, at the largest size class where both are correct:
        below 1, krn is the faster, and 1.00 is a tie."""
        gold = self.gold_language(host, example, ran_on)
        if gold is None:
            return None
        return self._largest(
            host,
            example,
            lambda size: verified_ratio(
                self._slot(host, example, size, KRN, ran_on), self._slot(host, example, size, gold, ran_on)
            ),
        )

    def krn_vs_known(self, host: str, example: str, ran_on: RanOn) -> Figure | None:
        """krn's median over the best known row's on `ran_on`, at the largest size class where both are correct, so no
        comparison crosses a size class: below 1, krn is the faster, and 1.00 is a tie."""
        return self._largest(
            host,
            example,
            lambda size: verified_ratio(
                self._slot(host, example, size, KRN, ran_on), self.known(host, example, size, ran_on)
            ),
        )

    def _largest(self, host: str, example: str, pick: Callable[[str], float | None]) -> Figure | None:
        """The figure that `pick` gives at the largest size class of an example on a machine where it gives one. The
        launch-bound class is never a speed statement, so only the classes above it are read."""
        for size in reversed(self.sizes(host, example)):
            if size == LAUNCH_BOUND:
                continue
            if (number := pick(size)) is not None:
                return Figure(size=size, number=number)
        return None

    def _slot(self, host: str, example: str, size: str, language: str, ran_on: RanOn) -> Measurement | None:
        """The record of a language in one slot, when it belongs to `ran_on`."""
        return self.cell(host, example, size, language, ran_on)


def _preferred(
    found: Sequence[Measurement], sources: Mapping[tuple[str, str], str]
) -> dict[tuple[str, RanOn, int, str, str, str], Measurement]:
    """One record per (machine, hardware line, device index, example, size class, language), of the file's current
    source: the census's source hash for the example and language, else the newest record's. A record written before the
    device index existed is device 0, the only device a line had then. Only the current source's runs count: `runs` is
    the timed runs of it, `failures` its runs that did not time the cell, with status and error, and same-source timed
    runs of one device that differ by more than DISPUTE_RATIO are disputed, with every value. Among them a timed run
    beats a failed one, then a record with a placement, then the later `measured_at`. A cell with no run of the current
    source keeps its newest record of an older source, with no runs, so it reads stale."""
    groups: defaultdict[tuple[str, RanOn, int, str, str, str], list[Measurement]] = defaultdict(list)
    for m in found:
        groups[m.host, m.line, m.device_index or 0, m.example, m.size_class, m.language].append(m)
    cells = {}
    for key, rows in groups.items():
        current = sources.get((key[3], key[5]), max(rows, key=_precedence).source_sha256)
        here = [r for r in rows if r.source_sha256 == current]
        if not here:
            cells[key] = replace(max(rows, key=_precedence), runs=0, failures=())
            continue
        latest = max(here, key=_precedence)
        timed = [r for r in here if r.ns is not None]
        same = sorted({r.median_ns for r in timed if r.ran_on in REFERENCES})
        failures = tuple((r.status, r.error) for r in here if r.ns is None) if latest.ns is not None else ()
        latest = replace(latest, runs=len(timed), failures=failures)
        if len(same) > 1 and same[-1] / same[0] > DISPUTE_RATIO:
            latest = replace(latest, disputed_ns=tuple(same))
        cells[key] = latest
    return cells


def _precedence(m: Measurement) -> tuple[bool, bool, str]:
    return m.ns is not None, m.ran_on in REFERENCES, m.measured_at or ""


def _fraction(version: Measurement | None) -> float | None:
    return version.sol_fraction if version is not None and version.verified else None


def _hardware(measurements: Sequence[Measurement]) -> list[Hardware]:
    """The hardware lines of the records, each machine's GPU and CPU, the GPU lines first."""
    lines = sorted({(m.host, m.line) for m in measurements}, key=lambda line: (line[1] is RanOn.CPU, line[0]))
    return [_line(host, ran_on, measurements) for host, ran_on in lines]


def _line(host: str, ran_on: RanOn, measurements: Sequence[Measurement]) -> Hardware:
    of_host = [m for m in measurements if m.host == host]
    on_line = [m for m in of_host if m.line is ran_on]
    cpu_line = ran_on is RanOn.CPU
    return Hardware(
        host=host,
        ran_on=ran_on,
        label=hardware_label(host, ran_on),
        machine=_most(m.machine for m in on_line),
        device=_most(m.device for m in on_line) if cpu_line else _most(m.machine for m in on_line),
        vendor=_hardware_names()[host]["cpu_vendor"] if cpu_line else _most(m.vendor for m in of_host) or "unknown",
        arch=_most(m.arch for m in on_line),
        cpu=_most(m.cpu for m in of_host),
        gpu=_most(m.gpu for m in of_host),
    )


def _most(values: Iterable[str | None]) -> str | None:
    """The value most records give, None where none gives one."""
    found = Counter(value for value in values if value)
    return found.most_common(1)[0][0] if found else None


def _order(m: Measurement) -> tuple[str, str, tuple[int, str], str]:
    return (m.host, m.example, size_of(m.size_class), m.language)


def _recency(m: Measurement | Count) -> str:
    return m.measured_at or ""


def _label(m: Measurement) -> str:
    if m.kernelbench_level is None or m.kernelbench_id is None:
        return "KernelBench entry not recorded"
    return f"KernelBench level {m.kernelbench_level}, problem {m.kernelbench_id}"


def _speed_of_light(
    peak: Peaks | None, bytes_moved: float | None, flop: float | None, unit: str
) -> tuple[float | None, str | None]:
    """The speed of light of a row's work on its device's peak for `unit`, with the reason it is missing when it is."""
    if peak is None:
        return None, "no peak table for this device"
    if bytes_moved is None or flop is None:
        return None, "the record has no work counts"
    sol = peak.speed_of_light_ns(bytes_moved, flop, unit)
    return (sol, None) if sol is not None else (None, peak.reason(unit))


def _number(text: str) -> float | None:
    return float(text) if text else None


def _integer(text: str) -> int | None:
    return int(text) if text else None


def _text(text: str) -> str | None:
    return text or None


def _flag(text: str) -> bool | None:
    return text.lower() == "true" if text else None


def _conditions(text: str) -> Conditions | None:
    """The conditions a record's JSON holds, None where the record holds none."""
    data = json.loads(text) if text else None
    if not data:
        return None
    reasons = data["throttle_reasons"]
    return Conditions(**{**data, "throttle_reasons": None if reasons is None else tuple(reasons)})


def _unavailable(text: str) -> str | None:
    """The class of a tokenizer failure, never the raw error text of the tool."""
    if not text:
        return None
    for needle, label in UNAVAILABLE_CLASSES:
        if needle in text:
            return label
    return "the tokenizers could not count this file"


def read_measurement(record: Mapping[str, str], hosts: Mapping[tuple[str, str], str], peaks: PeakTable) -> Measurement:
    language = languages.RENAMED.get(record["language"], record["language"])
    legacy = not record["kind"]
    ran_on = RanOn(record["ran_on"]) if record["ran_on"] else RanOn.UNKNOWN
    bytes_moved, flop, median_ns = _number(record["bytes"]), _number(record["flop"]), _number(record["median_ns"])
    unit = peaks.unit_of(record["example"])
    if peaks.is_emulated(record["example"], language):
        sol_ns, sol_reason = None, peaks.emulated_reason
    else:
        sol_ns, sol_reason = _speed_of_light(peaks.of(record["machine"], ran_on), bytes_moved, flop, unit)
    timed = record["status"] in TIMED
    return Measurement(
        host=hosts[record["machine"], record["stem"]],
        stem=record["stem"],
        example=record["example"],
        kernelbench_level=_integer(record["kernelbench_level"]),
        kernelbench_id=_integer(record["kernelbench_id"]),
        machine=record["machine"],
        vendor=record["vendor"],
        arch=record["arch"],
        cpu=_text(record["cpu"]),
        device=_text(record["device"]),
        gpu=_text(record["gpu"]),
        ran_on=ran_on,
        language=language,
        kind=languages.get(language).kind if legacy else Kind(record["kind"]),
        legacy=legacy,
        size_class=record["size_class"],
        status=record["status"],
        error=_text(record["error"]),
        max_error=_number(record["max_error"]),
        max_ulp=_number(record["max_ulp"]),
        measured_at=_text(record["measured_at"]),
        median_ns=median_ns,
        p10_ns=_number(record["p10_ns"]),
        p90_ns=_number(record["p90_ns"]),
        rcv=_number(record["rcv"]),
        drift=_number(record["drift"]),
        stable=_flag(record["stable"]),
        bytes=bytes_moved,
        flop=flop,
        unit=unit,
        sol_ns=sol_ns,
        sol_reason=sol_reason,
        sol_fraction=sol_ns / median_ns if timed and sol_ns and median_ns else None,
        achieved_gb_s=_number(record["achieved_gb_s"]),
        achieved_tflop_s=_number(record["achieved_tflop_s"]),
        clock=_text(record["clock"]),
        device_index=_integer(record["device_index"]),
        rejected=_flag(record["rejected"]),
        conditions=_conditions(record["conditions"]),
        profile_achieved_gb_s=_number(record["profile_achieved_gb_s"]),
        profile_achieved_tflop_s=_number(record["profile_achieved_tflop_s"]),
        profile_bound=_text(record["profile_bound"]),
        profile_gap=_number(record["profile_gap"]),
        profile_gpu_ms=_number(record["profile_gpu_ms"]),
        profile_kernels=_integer(record["profile_kernels"]),
        profile_occupancy=_number(record["profile_occupancy"]),
        profile_regs=_integer(record["profile_regs"]),
        profile_top_kernel=_text(record["profile_top_kernel"]),
        profile_top_ms=_number(record["profile_top_ms"]),
        profile_unavailable=_text(record["profile_unavailable"]),
        profile_wall_ms=_number(record["profile_wall_ms"]),
        tokens_kernel=_number(record["tokens_kernel"]),
        tokens_implementation=_number(record["tokens_implementation"]),
        tokens_zstd=_integer(record["tokens_zstd"]),
        tokens_lexical=_integer(record["tokens_lexical"]),
        tokens_unavailable=_unavailable(record["tokens_unavailable"]),
        source_sha256=_text(record["source_sha256"]),
    )


def read_count(record: Mapping[str, str]) -> Count:
    return Count(
        example=record["example"],
        kind=Kind(record["kind"]),
        language=record["language"],
        measured_at=_text(record["measured_at"]),
        source_sha256=_text(record["source_sha256"]),
        tokens_implementation=_number(record["tokens_implementation"]),
        tokens_kernel=_number(record["tokens_kernel"]),
        deepseek_implementation=_number(record["tokens_deepseek_implementation"]),
        deepseek_kernel=_number(record["tokens_deepseek_kernel"]),
        kimi_implementation=_number(record["tokens_kimi_implementation"]),
        kimi_kernel=_number(record["tokens_kimi_kernel"]),
        lines_implementation=_integer(record["lines_implementation"]),
        lines_kernel=_integer(record["lines_kernel"]),
    )
