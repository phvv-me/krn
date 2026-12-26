"""One benchmark row per run, the token row per version file the census counts, and the JSON file both are written
to."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from ._values import value
from .capacity import CPUAllocation
from .harness import Harness
from .languages import Kind
from .light import Light
from .placement import RanOn
from .protocol import Conditions

SCALING = "scaling"
TOKENS = "tokens"
EXCEEDED = "exceeded"


def verified_empty(row: dict) -> bool:
    """A recorded check of an entire empty shape with no measured kernel."""
    shape = row.get("empty_shape")
    return (
        row.get("status") == row.get("oracle_status") == "empty"
        and row.get("ran_on") == "unknown"
        and row.get("median_ns") is None
        and row.get("first_call_ns") is None
        and row.get("bytes") == row.get("flop") == 0
        and isinstance(shape, list)
        and 0 in shape
        and all(type(n) is int and n >= 0 for n in shape)
    )


def source_sha256(path: Path) -> str:
    """The SHA-256 of a version file's bytes: the `source_sha256` of its records, and the key a token count joins on."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exceeded(seconds: float) -> str:
    """The `error` of a run past its timeout, `exceeded <seconds> s`, which the report reads back for the limit."""
    return f"{EXCEEDED} {seconds:g} s"


@value
class Session:
    """Where a row's process sits in a campaign: the campaign, whose name and replicate give its `seed`, the
    environment the process ran in, the replicate, and the position of the process in the order that replicate drew. A
    process is one session, so rows of equal sessions share a process, and the statistics pool a language's processes,
    not its samples. One language timed in two environments is two versions, which the cross-environment A/A
    compares."""

    campaign: str
    environment: str
    replicate: int
    order: int

    def __post_init__(self) -> None:
        if ":" in self.campaign or ":" in self.environment:
            raise ValueError("a campaign or environment name holds no colon, which separates a session's fields")

    @classmethod
    def parse(cls, text: str) -> Session:
        """The session written `campaign:environment:replicate:order`, as --bench-session takes it."""
        campaign, environment, replicate, order = text.split(":")
        return cls(campaign=campaign, environment=environment, replicate=int(replicate), order=int(order))

    def __str__(self) -> str:
        return f"{self.campaign}:{self.environment}:{self.replicate}:{self.order}"

    @property
    def seed(self) -> int:
        """The seed every process of this campaign's replicate draws its inputs from, whatever its environment or resume
        pass, so a report can match its versions and its retries; another replicate draws other inputs."""
        return int.from_bytes(hashlib.sha256(f"{self.campaign}:{self.replicate}".encode()).digest()[:4])


@value
class Row:
    """One run: its example, language, machine, vendor, architecture and size class, its verdict, and the timing and the
    achieved rates of a passed run. `status` is `correct` when the size class checked the output, `loose` when the
    checked output is inside the tolerance and outside the example's agreement bound (`max_ulp` above the `ulp` of its
    `[tolerance]`: an approximate math function, or an evaluation order that loses more than the versions may differ
    by), which no ranking counts beside a `correct` row, `empty` for a checked empty result with zero declared work,
    `timed` when it had no oracle, `impossible` for a run whose `light` is past the limit (it replaces `correct`,
    `loose` or `timed`, and `oracle_status` keeps the check's own verdict), `failed` for an assertion, a
    mismatch, an exception or a placement the language does not expect,
    `unsupported` for a version the environment cannot run, `timeout` for a run that outlived the session's timeout in
    any phase and `skipped` otherwise. `error` holds the first 400 characters of the exception text of a failed or
    unsupported run, and the `exceeded <seconds> s` limit of a timeout.
    `kind` is the language's kind from `kbench.languages`. `clock` names the clock that read the median: `host` for
    every in-process language, the host time of a synchronized call (`kbench.protocol`), and `child` for Mojo and Julia,
    whose median is the child process's own host time for each call, read over its pipe. `measured_at` is the UTC time
    the row was made, to the second.

    `input_sets` is how many input sets the run drew apart from its seed and took its timed calls over in turn, one
    after another between batches and between isolated calls (`kbench.callee.Rotation`): up to four, two for a size
    class that moves more than 256 MiB, fewer where memory holds fewer (`kbench.data.input_sets`). After the timed
    series each set's call runs once more and its body checks that output, so `max_error` and `max_ulp` are the largest
    over the sets, and a version that returns an earlier call's output, or shares work across calls, fails.

    `prepared` says the timed call runs a plan the body built before it, so the planning (an algorithm chosen, a
    cuBLASLt heuristic queried, a graph recorded) is outside the time: the benched callable or its arguments hold an
    instance of a class `kbench.languages.PLANS` names (krn's `plan_matmul`, nvmath's `Matmul`, a krn or CUDA graph).
    None for a version timed in a child process, whose objects this process cannot read.

    `first_call_ns` is the host time of the call the body benched, the first call of the first set, synchronized before
    and after, and `first_call_cold` says it was the first call of that version file in the session: a cold call
    compiles, so its time less the median is what the first use of a kernel costs. A later size class of the same
    file reuses what the session compiled. Cold means cold for the process, not for the machine: krn, CuPy and Triton
    each keep compiled kernels on disk between processes, so a cold call after an earlier session loads what that
    session built, and only a session that starts from empty caches times a compile.

    `harness` is what timed the row besides its version (`kbench.harness`): the protocol, the flush, any guard and
    kbench's timing code. Two rows are compared only when their `harness_sha` is the same. `session` places the row's
    process in a campaign, None for a run outside one.

    `package_sha256`, `lock_sha256`, `driver` and `system` are the revision of what the version ran on
    (`kbench.build.Build`), so that rows of two campaigns compare by version.

    `light` is the row's share of its device's speed of light (`kbench.light`): the larger of the bytes the folder's
    `[work]` says it moved over the cold median against the device's bandwidth, and the operations it says it did over
    the faster of the cold and steady medians against the rate of the row's number type, at the clock the row ran at.
    A row past 1.05 has the status `impossible`, which no ranking counts: it did not do the work it claims, or the
    folder's `[work]` counts more than the device moves. Where the folder's `[work] direct` says its operation count is
    that of the direct algorithm, only the memory share can make a row impossible. None for a call off a GPU and on a
    host that knows no peak.

    `conditions` is what the device showed around the samples (`kbench.protocol.Conditions`). `rejected` is true when
    the series' drift is outside the protocol's [0.97, 1.03] bounds: the sample is kept and its verdict recorded, and no
    leaderboard may rank a rejected row. `stable` is the protocol's own verdict on spread and drift together.

    `device_index` is the ordinal of the device the host times on, as the process sees it (`CUDA_VISIBLE_DEVICES`
    renumbers it, so a card that a job reaches as GPU 1 reads 0), and None on a CPU.

    `ran_on` is the kind of device that executed the measured code, read from its framework after the call, and `device`
    is that device's name. `cpu` and `gpu` are the machine's facts that those names come from; `gpu` is None on a
    machine with no GPU. A placement no probe can read is `unknown`.

    The `tokens_*` fields are the size of the version file (`kbench.tokens`); `tokens_unavailable` says why its
    tokenizer counts are missing.

    The `profile_*` fields are the window around the timed call of `kbench.profile`, set only under `--bench-profile`:
    `profile_unavailable` says why the kernel fields are missing, and `profile_gap` is 1 - GPU time over wall time.
    `profile_threads`, `profile_shared_bytes` and `profile_wait_ms` describe the longest kernel of the window: the
    threads it started, the shared memory a block reserves and its wait between submit and start.

    The `steady_*` fields are the steady series (`kbench.protocol`), the runtime of a warmed machine repeating work:
    batches of `steady_batch_calls` back-to-back calls with one synchronize at each end, each sample a batch's time
    over its calls. A comparison ranks on them; `median_ns` and `samples_ns` are the isolated call's latency, flushed
    and synchronized before each sample. A child process that times itself has no steady series.

    `warm_ns` is the median of the last warmup window, calls back to back with no flush or pause between them: the
    time of a call the device meets warm. `median_ns` over it is what the flush and the pause before each sample cost
    this version, which on a GPU that clocks down when idle is several times for a short kernel.

    `warm_energy_j` is the energy of one warm call, the device's energy counter over the warmup by its calls.
    Clock readings cover warmup, batches including calibration, post-batch singles and isolated calls respectively.
    The sampling method distinguishes an active-time mean from an endpoint reading.

    `peak_device_bytes` is the most device memory this process held during the case, its setup and every input set's
    placement and first call, up to the timed series, less what it held when the case began, so a CUDA context or a
    framework pool an earlier case left does not count. It is sampled about every millisecond from the driver: NVML's
    used memory of this pid on NVIDIA, the card's device-wide used memory where the driver gives no per-process figure,
    and `currentAllocatedSize` of the default Metal device on Apple. None for a call placed on the CPU, and for a
    language timed in a child process, whose memory this process cannot read.
    """

    arch: str
    bytes: float
    cpu: str
    cpu_allocation: CPUAllocation | None = None
    device: str
    device_index: int | None
    example: str
    flop: float
    kind: Kind
    language: str
    machine: str
    ran_on: RanOn
    size_class: str
    sparsity: str = "dense"
    sparse_input: str | None = None
    input_nnz: int | None = None
    input_elements: int | None = None
    storage_bytes: int | None = None
    metadata_bytes: int | None = None
    pack_ns: int | None = None
    product_route: str | None = None
    input_hashes: tuple[str, ...] | None = None
    packed_inputs: tuple[dict[str, int | str | None], ...] | None = None
    check_schedules: tuple[dict | None, ...] | None = None
    input_revision: int = 1
    dtype: str = ""
    requested_kind: str | None = None
    folder: str | None = None
    host_gpus: tuple[str, ...] = ()
    source_sha256: str
    package_sha256: str | None = None
    lock_sha256: str | None = None
    driver: str | None = None
    system: str | None = None
    workload_sha256: str | None = None
    resume_sha256: str | None = None
    source_changed: bool = False
    empty_shape: tuple[int, ...] | None = None
    oracle_status: str | None = None
    input_sets: int | None = None
    prepared: bool | None = None
    status: str
    tokens_lexical: int
    vendor: str
    achieved_gb_s: float | None = None
    achieved_tflop_s: float | None = None
    clock: str | None = None
    clock_mhz: float | None = None
    conditions: Conditions | None = None
    drift: float | None = None
    error: str | None = None
    first_call_cold: bool | None = None
    first_call_ns: float | None = None
    gpu: str | None = None
    harness: Harness | None = None
    harness_sha: str | None = None
    kernelbench_id: int | None = None
    kernelbench_level: int | None = None
    light: Light | None = None
    max_error: float | None = None
    max_ulp: float | None = None
    measured_at: str | None = None
    median_ns: float | None = None
    p10_ns: float | None = None
    p90_ns: float | None = None
    peak_device_bytes: int | None = None
    profile_achieved_gb_s: float | None = None
    profile_achieved_tflop_s: float | None = None
    profile_artifact: str | None = None
    profile_bound: str | None = None
    profile_gap: float | None = None
    profile_gpu_ms: float | None = None
    profile_kernels: int | None = None
    profile_occupancy: float | None = None
    profile_regs: int | None = None
    profile_shared_bytes: int | None = None
    profile_threads: int | None = None
    profile_top_kernel: str | None = None
    profile_top_ms: float | None = None
    profile_unavailable: str | None = None
    profile_wait_ms: float | None = None
    profile_wall_ms: float | None = None
    native_precision: bool | None = None
    rcv: float | None = None
    rejected: bool | None = None
    samples_effective: float | None = None
    samples_ns: tuple[int, ...] | None = None
    seed: int | None = None
    session: Session | None = None
    stable: bool | None = None
    warmup_calls: int | None = None
    calibration_batches: int | None = None
    clock_mode: str | None = None
    steady_clock_mhz: float | None = None
    post_batch_clock_mhz: float | None = None
    post_batch_ns: float | None = None
    post_batch_samples_ns: tuple[int, ...] | None = None
    steady_batch_calls: int | None = None
    steady_batch_ns: tuple[int, ...] | None = None
    steady_calls_per_second: float | None = None
    steady_stable: bool | None = None
    cyclomatic_kernel: int | None = None
    cyclomatic_implementation: int | None = None
    steady_drift: float | None = None
    steady_effective: float | None = None
    steady_median_ns: float | None = None
    steady_samples_ns: tuple[int, ...] | None = None
    tokens_implementation: float | None = None
    tokens_kernel: float | None = None
    tokens_unavailable: str | None = None
    tokens_zstd: int | None = None
    warm_clock_mhz: float | None = None
    warm_energy_j: float | None = None
    warm_ns: float | None = None
    warm_samples_ns: tuple[int, ...] | None = None


@value
class ScalingRow:
    """How one version scaled on one device over the rungs of a ladder session (`kbench.scaling`), written beside the
    rows of its rungs. Its `status` is `scaling`, which marks it as no measurement of its own: every number is read
    from the rung rows of the same session, example, language and device, whose size classes are
    `<size_class>-rung<position>`. `size_class` is the timed class the ladder ends at, `rungs` the rungs that were
    timed and `rungs_rejected` those among them whose drift the protocol rejected.

    `floor_ns` is the median of the smallest rung, whose operations and bytes are `floor_flop` and `floor_bytes`.
    `rate_tflop_s` and `rate_gb_s` are the asymptotic rate, the highest rate a whole call reached on any rung.
    `half_flop` and `half_bytes` are the work at which a whole call first reaches half of that rate, and None when
    the smallest rung already runs that fast.

    The `line_*` fields are the line `ns = line_alpha_ns + flop / rate` fitted to the rungs on relative error:
    `line_tflop_s` is its rate (None for a slope that is not positive), `line_error` its largest relative miss over the
    rungs, and `line_fits` is false when that miss is above 15 percent, so no reader takes the line for the version."""

    arch: str
    device: str
    device_index: int | None
    example: str
    floor_bytes: float
    floor_flop: float
    floor_ns: float
    kind: Kind
    language: str
    line_alpha_ns: float
    line_error: float
    line_fits: bool
    machine: str
    measured_at: str
    ran_on: RanOn
    rate_gb_s: float
    rate_tflop_s: float
    rungs: int
    rungs_rejected: int
    size_class: str
    source_sha256: str
    vendor: str
    half_bytes: float | None = None
    half_flop: float | None = None
    line_tflop_s: float | None = None
    status: str = SCALING


@value
class TokenRow:
    """The size of one version file, counted with no run. Its `status` is
    `tokens`, which marks it as no measurement: the report reads it only to fill the token counts of the records with
    the same `source_sha256` and language. `kind` is the language's kind from `kbench.languages`, and `measured_at` the
    UTC time the file was counted, to the second."""

    example: str
    kind: Kind
    language: str
    measured_at: str
    source_sha256: str
    tokens_implementation: float | None
    tokens_kernel: float | None
    tokens_lexical: int
    tokens_unavailable: str | None
    tokens_zstd: int | None
    tokens_deepseek_implementation: float | None = None
    tokens_deepseek_kernel: float | None = None
    tokens_kimi_implementation: float | None = None
    tokens_kimi_kernel: float | None = None
    lines_implementation: int | None = None
    lines_kernel: int | None = None
    status: str = TOKENS


def write_json(rows: Sequence[Row | ScalingRow | TokenRow], path: Path, *, checkpoint: Path | None = None) -> None:
    """Publish complete rows in one replacement so readers can use the last checkpoint during a write."""
    content = (json.dumps([asdict(row) for row in rows], indent=2) + "\n").encode()
    if checkpoint is not None:
        publish(content, checkpoint)
    publish(content, path)


def publish(content: bytes, target: Path) -> None:
    pending = target.with_name(f".{target.name}.{uuid4().hex}.partial")
    try:
        pending.write_bytes(content)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


class Recorder:
    """The rows of one session, in the order their tests ran."""

    def __init__(self) -> None:
        self.rows: list[Row] = []

    def add(self, row: Row) -> None:
        self.rows.append(row)
