import asyncio
import logging
import os
import sys
import warnings
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cache, partial
from math import prod
from typing import TYPE_CHECKING, TypeGuard, overload

from .._devices.access import require_stream_owner
from .._internals.arithmetic import ceildiv
from .._internals.dataclass import node, value
from ..cache.tuning import TuningDb as TuningDb
from ..compiler.arithmetic_spec import ArithmeticSpec, Family
from ..compiler.contract import NumericContract, Reproducibility
from ..compiler.envelope import Envelope
from ..compiler.performance import warn_once
from ..compiler.resolve import OperationRequirement, Realized, resolve
from ..errors import PerformanceWarning, PrecisionWarning, Span, TargetError
from ..facts.targets import NV, Apple, Target, all_targets
from ..frontend.memory import Matrix, Tensor, Vector
from ..hw.system import System
from ..layout import product_shape
from ..runtime.api import Device, Event, Stream, current_stream, default_device, place
from ..runtime.settings import Settings, current_settings, retained
from ..types.numbers.floating import (
    FloatingPoint,
    acc,
    bf16,
    f16,
    f32,
    f64,
    fp,
    name_of,
    product_type,
)

if TYPE_CHECKING:
    from ..la.sparse import N2M4, NM, Coo, Rows

from ..lang.apple import mps, mpsgraph, npu
from ..lang.nv import cublas, cublaslt, cusparse
from . import lib_kernels, lib_ours
from .attention import attention as attention
from .attention import explain_attention as explain_attention
from .candidates import (
    EIGHT,
    NARROW,
    PLANNED,
    Candidate,
    Compute,
    Declined,
    Epilogue,
    LayoutDeclined,
    LibOptions,
    LibraryTargetError,
    MatmulCandidate,
    Mode,
    Op,
    Operands,
    OperationOperands,
    Precision,
    Problem,
    SpmmCandidate,
    SpmmOperands,
    SpmvCandidate,
    SpmvOperands,
)
from .candidates import (
    NoCandidate as NoCandidate,
)
from .constants import CONTEST_MILLISECONDS, FAR
from .general import General
from .held import held
from .tiles import launches

log = logging.getLogger(__name__)
TUNE_MILLISECONDS = 20.0
WARM_MILLISECONDS = 50.0  # what a candidate's first call is always given to finish
TUNE_WINDOWS = 4
LAZY_CONTEST_CALL = 8  # the call of a problem that holds its contest under lazy tuning


VENDOR_LIBRARIES = frozenset({"cublaslt", "cusparse", "hipblaslt", "mps", "mpsgraph", "npu", "mkl", "onednn"})


@node
class Choice:
    """What accepts a problem, worked out once: `eligible` is every candidate that takes it (variants included), `pool`
    those that count for the default, in the static order of the target, and `key` is where its winner is stored."""

    candidates: Mapping[Op, Sequence[Candidate]]
    order: tuple[str, ...]
    eligible: tuple[Candidate, ...]
    pool: tuple[Candidate, ...]
    key: str


@node
class Measurement:
    """One timed candidate of a contest: the tuning key it belongs to, the algorithm it ran (`Candidate.algorithm`), the
    numerical policy it ran under (the contract key) and its milliseconds per call."""

    key: str
    algorithm: str
    policy: str
    milliseconds: float


def _bit_exact(guarantee: Reproducibility) -> bool:
    """Whether a launch promises its bits: REPEATABLE and PORTABLE do, NATIVE does not."""
    return guarantee.rank >= Reproducibility.REPEATABLE.rank


@dataclass(slots=True)
class Dispatcher:
    target: Target
    candidates: Mapping[Op, Sequence[Candidate]]
    tuning: TuningDb
    mode: Mode
    per_op: Mapping[Op, Mode]
    fingerprint: str
    tune: str = "lazy"
    seen: dict[str, int] = field(default_factory=dict)
    measurements: list[Measurement] = field(default_factory=list)
    choices: dict[tuple[type[Candidate], Problem], Choice] = field(default_factory=dict)
    declined: dict[tuple[type[Candidate], Problem], dict[str, str]] = field(default_factory=dict)
    scope: NumericContract = field(default_factory=NumericContract)
    streams: weakref.WeakSet[Stream] = field(default_factory=weakref.WeakSet)
    resolutions: dict[Problem, Problem] = field(default_factory=dict)

    def launch[O: OperationOperands](
        self, kind: type[Candidate[O]], problem: Problem, operands: O, stream: Stream
    ) -> None:
        """Choose, then enqueue on `stream`; a candidate that declines while planning is skipped from then on."""
        problem = self.resolved(problem)
        layout: list[str] = []
        try:
            self._launch(kind, problem, operands, stream, layout)
        finally:
            for name in layout:
                self.declined.get((kind, problem), {}).pop(name, None)

    def _launch[O: OperationOperands](
        self, kind: type[Candidate[O]], problem: Problem, operands: O, stream: Stream, layout: list[str]
    ) -> None:
        while True:
            candidate = self.choose(kind, problem, capturing=stream.capturing, operands=operands)
            self.admit(candidate, problem, stream)
            try:
                candidate.run(problem, operands, stream)
            except Declined as reason:
                if isinstance(reason, LayoutDeclined):
                    layout.append(candidate.name)
                self.declined.setdefault((kind, problem), {})[candidate.name] = str(reason)
                self.choices.pop((kind, problem), None)
                log.info("lib: %s declined %s: %s", candidate.name, problem.op, reason)
            else:
                self.streams.add(stream)
                return

    def admit(self, candidate: Candidate, problem: Problem, stream: Stream) -> None:
        """Refuse a launch of `candidate` on `stream` that fails a check `launch` makes before each call.

        The checks are the contract of the streams in use (`_refuse_streams`) and the arithmetic the call asks for
        (`_effective`).
        """
        self._refuse_streams(candidate, problem, len(self.streams) + (stream not in self.streams))
        if problem.arithmetic is not None:
            self._effective(candidate, problem)

    def resolved(self, problem: Problem) -> Problem:
        """The problem whose requirement is what the scope and that requirement realize together, so every candidate,
        cache key and adapter reads one contract. The scope is the dispatcher's for good, so each problem is resolved
        once and read back on a repeated call; a problem resolved already, as `launch` gets one from a library call,
        resolves to itself."""
        if (kept := self.resolutions.get(problem)) is not None:
            return kept
        realized = resolve(self.scope, problem.requirement)
        request = problem.requirement or OperationRequirement()
        same = (request.reproducibility, request.invariance) == (realized.guarantee, realized.invariance)
        resolved = (
            problem
            if same
            else replace(
                problem,
                requirement=replace(request, reproducibility=realized.guarantee, invariance=realized.invariance),
            )
        )
        return self.resolutions.setdefault(problem, resolved)

    def realized(self, kind: type[Candidate], problem: Problem) -> Realized:
        """What `choose` would run for the problem and what it guarantees, planned without enqueuing anything. A launch
        that promises its bits also reports the envelope they depend on."""
        problem = self.resolved(problem)
        candidate = self.choose(kind, problem, capturing=False)
        self._refuse_streams(candidate, problem, len(self.streams))
        realized = resolve(self.scope, problem.requirement)
        choice = self.choices[kind, problem]
        tuning = candidate.name if self._stored(choice, choice.eligible, problem) is candidate else "static"
        envelope = self._envelope(candidate, problem, tuning) if _bit_exact(realized.guarantee) else None
        effective = self._effective(candidate, problem)
        return replace(realized, operation=problem.op, algorithm=candidate.name, envelope=envelope, effective=effective)

    def named(self, problem: Problem, algorithm: str) -> Realized:
        """What a body of the target's own, which the dispatcher does not list, guarantees for the problem: the device's
        arithmetic, under the contract the scope realizes, which a call that asks for more is refused by name."""
        problem = self.resolved(problem)
        realized = resolve(self.scope, problem.requirement)
        if realized.guarantee is not Reproducibility.NATIVE:
            raise LibraryTargetError(
                f"lib.{problem.op}={algorithm}",
                self.target.arch,
                f"{algorithm} guarantees native, not reproducibility={realized.guarantee}",
                "use lib.mode=auto, or run it as ours",
            )
        effective = ArithmeticSpec(family=Family.MATRIX)
        return replace(realized, operation=problem.op, algorithm=algorithm, envelope=None, effective=effective)

    def _refuse_streams(self, candidate: Candidate, problem: Problem, streams: int) -> None:
        """Refuse a launch whose contract the `streams` it shares break, naming the setting that restores it."""
        if reason := candidate.stream_refusal(problem, streams, os.environ):
            raise TargetError(
                f"{problem.op} reproducibility={problem.contract.reproducibility}",
                self.target.arch,
                reason,
                "launch on one stream, or set the environment variable the reason names",
            )

    def _effective(self, candidate: Candidate, problem: Problem) -> ArithmeticSpec:
        """The arithmetic the route realizes under the process environment. An explicit arithmetic request that it does
        not confirm, by a different value or by an unknown one, is refused, and the message names the environment."""
        effective = candidate.effective(problem, os.environ)
        if problem.arithmetic is None or not (violated := problem.arithmetic.violated_by(effective)):
            return effective
        environment = ", ".join(f"{name}={value}" for name, value in effective.environment or ()) or "none"
        labels = [
            f"{field} unstated" if getattr(effective, field) is None else f"{field} different" for field in violated
        ]
        entry = candidate.opaque(problem, self.target)
        vendor = "" if entry is None else f"; {entry.name} runs inside one vendor instruction: {entry.documented}"
        raise TargetError(
            f"{problem.op} arithmetic",
            self.target.arch,
            f"{candidate.name} does not confirm {', '.join(violated)} ({', '.join(labels)}) "
            f"with environment {environment}{vendor}",
            "request only the arithmetic this route realizes, or unset the variable named above",
        )

    def _envelope(self, candidate: Candidate, problem: Problem, tuning: str) -> Envelope:
        """The live values of this call that its bits depend on. The dispatcher holds no device, so the toolchain and
        driver read "not probed"; the streams this dispatcher has launched on give the stream assumption."""
        streams = len(self.streams)
        return Envelope(
            algorithm=candidate.name,
            target=self.target.arch,
            compiler="not probed",
            driver="not probed",
            library=candidate.library_version(),
            workspace_bytes=problem.options.workspace_bytes,
            stream="single" if streams <= 1 else f"{streams} streams",
            threads=problem.options.threads,
            lanes=0,
            tuning=tuning,
        )

    def choose[O: OperationOperands](
        self,
        kind: type[Candidate[O]],
        problem: Problem,
        *,
        capturing: bool,
        operands: O | None = None,
        calls: int = 1,
    ) -> Candidate[O]:
        """Capability check, the user's filter, the measured winner, then the target's static preference.

        The contest that finds the winner is held by the call that reaches `LAZY_CONTEST_CALL` under `lazy` tuning and
        by the first under `eager`, and the call waits for it.

        kind: the class of candidates that run the operation (`MatmulCandidate`, `SpmvCandidate`, `SpmmCandidate`).
        problem: as `resolved` gives it, which every caller has done.
        calls: how many calls the choice stands for; a plan stands for `LAZY_CONTEST_CALL`, as it is made to be called
        many times.
        """
        order = self.target.library_preference.get(problem.op, ())
        choice = self.choices.get((kind, problem))
        if choice is None or choice.candidates is not self.candidates or choice.order != order:
            choice = self.choices[kind, problem] = self._accepted(kind, problem, order)
        eligible, pool = choice.eligible, choice.pool
        if capturing:
            eligible = tuple(c for c in eligible if c.capturable(problem, operands))
            pool = tuple(c for c in pool if c.capturable(problem, operands))
            if not pool:
                names = ", ".join(c.name for c in choice.pool)
                raise NoCandidate(f"{problem.op}: {names} cannot enqueue while a graph is captured; run once before")
        if (stored := self._stored(choice, eligible, problem)) is not None:
            return stored
        before = self.seen.get(choice.key, 0)
        self.seen[choice.key] = seen = before + calls
        if (
            operands is not None
            and len(eligible) > 1
            and not capturing
            and not _bit_exact(problem.contract.reproducibility)
            and (self.tune == "eager" or (self.tune == "lazy" and before < LAZY_CONTEST_CALL <= seen))
        ):
            self._contest(choice.key, problem, [*pool, *(c for c in eligible if c.contender)], operands)
            return self._stored(choice, eligible, problem) or pool[0]
        return pool[0]

    def _stored(self, choice: Choice, eligible: Sequence[Candidate], problem: Problem) -> Candidate | None:
        """The candidate the stored winner names, if it is eligible for this call and, under a bit-exact contract, was
        measured in the envelope this launch runs in. A winner that no longer takes the problem at all is dropped."""
        stored = self.tuning.winners.get(choice.key)
        if stored is None:
            return None
        if match := next((c for c in eligible if c.name == stored), None):
            if not _bit_exact(problem.contract.reproducibility):
                return match
            if self.tuning.envelopes.get(choice.key) == self._envelope(match, problem, stored).key:
                return match
            log.info(
                "lib: %s's stored winner for %s was measured in another envelope; the static choice stands",
                stored,
                problem.op,
            )
        elif all(c.name != stored for c in choice.eligible):
            log.info("lib: %s is no longer eligible for %s; its stored winner is dropped", stored, problem.op)
            self.tuning.drop(choice.key)
        return None

    def _accepted[O: OperationOperands](
        self, kind: type[Candidate[O]], problem: Problem, order: tuple[str, ...]
    ) -> Choice:
        candidates = [c for c in self.candidates[problem.op] if isinstance(c, kind)]
        declined = self.declined.get((kind, problem), {})
        refused = {
            c.name: declined.get(c.name)
            or c.unavailable(self.target)
            or (
                f"{c.name} has no {problem.precision} precision contract"
                if problem.precision not in c.precisions
                else None
            )
            or c.contract_refusal(problem.contract)
            or c.refusal(problem, self.target)
            for c in candidates
        }
        mode = self.per_op.get(problem.op, self.mode)
        library = "cublaslt" if mode is Mode.CUBLAS else mode.value
        if library in VENDOR_LIBRARIES and library not in self.target.libraries:
            served = ", ".join(sorted({t.vendor for t in all_targets() if library in t.libraries}))
            alternatives = ", ".join(self.target.library_preference.get(problem.op, ("ours",)))
            raise LibraryTargetError(
                f"lib.{problem.op}={mode}",
                self.target.arch,
                f"{library} supports {served} targets, not {self.target.vendor}",
                f"use lib.mode=auto or one of {alternatives}",
            )
        wanted = [c for c in candidates if refused[c.name] is None]
        if not wanted and problem.precision.reduced:
            raise TargetError(
                f"matmul precision={problem.precision}",
                self.target.arch,
                "; ".join(f"{name}: {reason}" for name, reason in refused.items())
                or "no library implements this precision",
                "use precision=Compute.STRICT or select a target and library that implement this precision",
            )
        eligible = [c for c in wanted if mode is Mode.AUTO or c.origin.value == mode.value or c.name == library]
        pool = sorted(
            (c for c in eligible if not c.contender),
            key=lambda c: order.index(c.name) if c.name in order else len(order),
        )
        if not pool:
            reasons = [f"{name}: {why}" for name, why in refused.items() if why]
            excluded = [c.name for c in wanted if c not in eligible]
            message = f"{problem.op}: " + "; ".join(
                [
                    *reasons,
                    *([f"lib.mode={mode} excludes {', '.join(excluded)}"] if excluded else []),
                ]
            )
            if mode is not Mode.AUTO:
                alternatives = ", ".join(c.name for c in wanted) or "ours with a supported dtype and layout"
                raise LibraryTargetError(
                    f"lib.{problem.op}={mode}",
                    self.target.arch,
                    message or f"the {mode} library has no adapter for this target",
                    f"use lib.mode=auto; available alternatives: {alternatives}",
                )
            raise NoCandidate(message)
        names = ",".join(name_of(d) for d in problem.dtypes)
        shape = f"{problem.bucket}|{problem.precision}|{problem.options.numerics_key}|{problem.options.threads}"
        key = (
            f"{self.fingerprint}|{self.target.arch}:{self.target.fingerprint[:12]}|{problem.op}|{names}|{shape}"
            f"|{problem.layout}|{problem.epilogue}|{problem.contract.key}|{problem.arithmetic}"
        )
        return Choice(self.candidates, order, tuple(eligible), tuple(pool), key)

    def _contest[O: OperationOperands](
        self, key: str, problem: Problem, contest: Sequence[Candidate[O]], operands: O
    ) -> None:
        """`_measure` on a thread of its own that the caller waits for.

        The contest's event loop then never meets one the caller runs. A contest the caller's calls go on beside shares
        the interpreter with them: it slowed each call of a 64 by 64 product from 16 to 50 microseconds on a GB10 and
        was still unsettled after 7000 calls.
        """
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="krn-lib-contest") as pool:
            pool.submit(self._measure, key, problem, contest, operands).result()

    def _measure[O: OperationOperands](
        self, key: str, problem: Problem, contest: Sequence[Candidate[O]], operands: O
    ) -> None:
        """Time the contest, the static choice first, on a private stream outside any capture; persist the winner and
        keep a record of every timing with its algorithm and numerical policy. A contest the device has no memory to
        time, its private output beside the call's own tensors, leaves the static choice standing unpersisted."""
        try:
            times = asyncio.run(self._atime_all(problem, contest, operands))
        except MemoryError as reason:
            log.info(
                "lib: %s %s has no memory to time its contest; the static choice stands: %s",
                problem.op,
                problem.bucket,
                reason,
            )
            return
        algorithms = {c.name: c.algorithm(problem, operands) for c in contest if c.name in times}
        self.measurements += [
            Measurement(key, algorithms[name], problem.contract.key, ms) for name, ms in times.items()
        ]
        if not (contest := [c for c in contest if c.name in times]):
            return
        best = min(contest, key=lambda c: times[c.name])
        if times[best.name] > 0.9 * times[contest[0].name]:
            best = contest[0]
        self.tuning.put(key, best.name, self._envelope(best, problem, best.name).key)
        log.info("lib: %s %s -> %s %s", problem.op, problem.bucket, best.name, times)

    async def _atime_all[O: OperationOperands](
        self, problem: Problem, contest: Sequence[Candidate[O]], operands: O
    ) -> dict[str, float]:
        device = default_device()
        stream = device.stream()
        with stream:
            operands = operands.private(device)
        times: dict[str, float] = {}
        for sweep in (list(contest), list(reversed(contest))):
            for candidate in sweep:
                fastest = min(times.values(), default=None)
                if fastest is not None and times.get(candidate.name, 0.0) >= FAR * fastest:
                    continue
                if fastest is not None and fastest > CONTEST_MILLISECONDS and candidate.name not in times:
                    continue
                if (milliseconds := await self._awindow(candidate, problem, operands, stream, fastest)) is not None:
                    times[candidate.name] = min(milliseconds, times.get(candidate.name, milliseconds))
        return times

    async def _awindow[O: OperationOperands](
        self, candidate: Candidate[O], problem: Problem, operands: O, stream: Stream, fastest: float | None
    ) -> float | None:
        """Milliseconds per call of the best timed window of a candidate, or None if it declines the problem. A
        candidate whose first timed call is `FAR` times the `fastest` so far and past `CONTEST_MILLISECONDS` has lost,
        and its time is that call's: the windows of a slow candidate on a large problem would hold the device for
        seconds. A shorter call is mostly its launch's latency, which calls in a row hide, so it is no time a call: a
        64 by 64 product's first call cut its kernel at 0.2 ms beside cuBLASLt's 0.021 a call in a row, while in a row
        the kernel takes 0.0064 on a GB10. One whose warm call has not
        finished `FAR` times the `fastest` after it was queued (`WARM_MILLISECONDS` at least, which a first call may
        take beyond its work) has lost too, and its time is that wait: the device runs that one call of it and no
        other, and the contest goes on without waiting for it."""
        try:
            candidate.run(problem, operands, stream)
        except (Declined, TargetError) as reason:
            log.info("lib: %s declined %s while timing: %s", candidate.name, problem.op, reason)
            return None
        if fastest is not None:
            limit = max(FAR * fastest, WARM_MILLISECONDS)
            try:
                await asyncio.wait_for(_afinished(stream.record()), limit / 1e3)
            except TimeoutError:
                return limit
        begin = stream.record()
        candidate.run(problem, operands, stream)
        probe = stream.record()
        await probe
        first = probe.elapsed_since(begin)
        if fastest is not None and first > max(FAR * fastest, CONTEST_MILLISECONDS):
            return first
        repeats = min(max(int(TUNE_MILLISECONDS / max(first, 1e-3)), 2), 2000)
        windows = []
        for _ in range(TUNE_WINDOWS):
            begin = stream.record()
            for _ in range(repeats):
                candidate.run(problem, operands, stream)
            end = stream.record()
            await end
            windows.append(end.elapsed_since(begin) / repeats)
        return min(windows[1:])


async def _afinished(event: Event) -> None:
    await event


def fingerprint(candidates: Mapping[Op, Sequence[Candidate]]) -> str:
    return ";".join(sorted({f"{c.name}={c.library_version()}" for cs in candidates.values() for c in cs}))


_snapshots: dict[str, Settings] = {}


def dispatcher(target: Target) -> Dispatcher:
    """The dispatch for a call on `target`, the device the call runs on, not the machine's default."""
    snapshot = current_settings()
    _snapshots[snapshot.key] = snapshot
    return _dispatcher(snapshot.key, target)


@cache
def _dispatcher(key: str, target: Target) -> Dispatcher:
    """Built on the first call from the facts of the machine; adapters load only for libraries the loader finds, and
    the NVIDIA ones on every NVIDIA machine, whose wheels the loader cannot see: each says in `unavailable` if its is
    missing."""
    snapshot = _snapshots[key]
    machine = System()
    listed: list[Candidate] = [*lib_ours.CANDIDATES]
    if "cublaslt" in target.libraries:
        listed += cublaslt.CANDIDATES
    if "cusparse" in target.libraries:
        listed += cusparse.CANDIDATES
    listed += [candidate for candidate in PLANNED if candidate.library in machine.libraries]
    found: dict[Op, list[Candidate]] = {op: [] for op in Op}
    for candidate in listed:
        found[candidate.op].append(candidate)
    mode = Mode(snapshot.lib.mode)
    per_op = {op: Mode(value) for op in Op if (value := getattr(snapshot.lib, op.value)) is not None}
    tuning = TuningDb(snapshot.cache.path / "lib_tuning.json")
    tune = snapshot.lib.tune
    return Dispatcher(
        target,
        found,
        tuning,
        mode,
        per_op,
        fingerprint(found),
        tune,
        scope=NumericContract.of(snapshot.numerics),
    )


def _refuse_bias(bias: Vector | None, out: Matrix) -> None:
    """Refuse a bias of another type than the product's output, which every body adds it in."""
    if bias is not None and bias.dtype != out.dtype:
        raise TypeError(
            f"matmul's bias is {bias.dtype} and its output {out.dtype}: a bias takes the output's type, so convert the "
            f"bias to {out.dtype}"
        )


def _call_device(*arguments: Tensor | Vector | None) -> Device:
    """The device a library call runs on: the one its device tensors live on, refused by name when they live on several
    (`place` names them), and the default device when no argument is a device tensor."""
    return place(tuple(argument for argument in arguments if argument is not None))


def _warn_reduced_accumulation(precision: Compute, arch: str, caller: Span) -> None:
    """Once per call site, operation (with its precision) and target; the caller's span is the call site."""
    warn_once(
        f"matmul precision={precision}",
        arch,
        "reduced-accumulation",
        "explicit library precision; TF32 truncates input mantissas; split schemes change intermediate arithmetic; "
        "no uniform ulp bound; use precision=Compute.STRICT for full f32 inputs and accumulation",
        PrecisionWarning,
        caller,
    )


def _matmul_problem(
    a: Matrix,
    b: Matrix,
    dtypes: tuple[type[FloatingPoint], type[FloatingPoint], type[FloatingPoint]],
    target: Target,
    precision: Compute,
    epilogue: Epilogue,
    options: LibOptions | None,
    requirement: OperationRequirement | None,
) -> Problem:
    """The product of `a` and `b` read and held in `dtypes`, the types of its two operands and of its result."""
    problem = Problem(
        Op.MATMUL,
        dtypes,
        (a.shape[0], b.shape[1], a.shape[1]),
        options or LibOptions.of(target, precision),
        epilogue,
        precision=precision,
        requirement=requirement,
    )
    _refuse_precision(problem, target)
    return problem


def _refuse_precision(problem: Problem, target: Target) -> None:
    """Refuse FP64 emulation off NVIDIA Ampere (sm_80) and newer, and a mantissa count that no emulated float64 multiply
    reads, by name: the emulation is cuBLASLt's fixed-point scheme."""
    emulated_f64 = problem.precision is Compute.EMULATED and problem.dtypes == (f64, f64, f64)
    if emulated_f64 and not target.fp64_emulation:
        raise TargetError(
            "matmul precision=emulated",
            target.arch,
            "FP64 emulation needs an NVIDIA tensor-core device (Ampere, sm_80, or newer)",
            'use precision="exact" for native float64, or run this multiply on an NVIDIA Ampere-or-newer device',
        )
    if problem.options.mantissa_bits and not emulated_f64:
        raise TargetError(
            f"matmul mantissa_bits={problem.options.mantissa_bits}",
            target.arch,
            f"mantissa_bits sets the bit count of FP64 emulation, and precision={problem.precision} on "
            f"{'/'.join(name_of(d) for d in problem.dtypes)} does not run it",
            'set precision="emulated" with float64 operands, or leave mantissa_bits at 0',
        )


def _class_of(operands: Operands, problem: Problem, stream: Stream | None) -> Hashable:
    """The problem of a product as the choice of its body reads it: the types, the size class of each extent, and what
    else changes which body takes it."""
    sizes = tuple(extent.bit_length() for extent in problem.shape)
    return problem.dtypes, sizes, problem.epilogue, problem.precision, problem.requirement, operands.bias is None


def _pinned() -> str | None:
    """The body `lib.matmul` (or `lib.mode`) pins the product to, or None to let the fastest take it."""
    lib = current_settings().lib
    mode = lib.matmul or lib.mode
    return None if mode == "auto" else mode


def _prepared_portable(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    """The launch of the dispatcher's choice for the problem, its contest held and checks made at once.

    What that candidate builds on every call is made once (the kernel, its tiling and launch geometry, or the vendor's
    plan and workspace), or the launch is the dispatcher's own for a candidate that holds none or declines to.
    """
    device = operands.out.device
    stream = stream or device.launch_stream()
    dispatch = dispatcher(device.target)
    problem = dispatch.resolved(problem)
    candidate = dispatch.choose(MatmulCandidate, problem, capturing=False, operands=operands, calls=LAZY_CONTEST_CALL)
    if (prepare := getattr(candidate, "prepare", None)) is not None:
        dispatch.admit(candidate, problem, stream)
        try:
            run = prepare(problem, operands, stream)
        except Declined as reason:
            log.info("lib: %s cannot prepare %s: %s", candidate.name, problem.op, reason)
        else:
            dispatch.streams.add(stream)
            return run
    return partial(dispatch.launch, MatmulCandidate, problem, operands, stream)


def _placed(operands: Operands, problem: Problem, stream: Stream | None) -> Device:
    """The device `matmul` placed the product on, where it made or took the result."""
    return operands.out.device


@partial(General, key=_class_of, pin=_pinned, prepare=_prepared_portable, device=_placed)
def multiplied(operands: Operands, problem: Problem, stream: Stream | None) -> None:
    """The product of `operands`, queued on `stream`.

    It runs the library's candidates for the target, krn's own kernel and the vendor's (`dispatcher`), or on a device
    with a matrix engine of its own the body that is fastest for the problem, measured once on its first call."""
    stream = stream or operands.out.device.launch_stream()
    try:
        dispatcher(operands.out.device.target).launch(MatmulCandidate, problem, operands, stream)
    except NoCandidate as refused:
        if isinstance(refused, LibraryTargetError):
            raise
        raise Declined(str(refused)) from refused


def _native(problem: Problem, who: str) -> None:
    """Refuse, naming `who`, what a vendor body does not take of a product: an epilogue, a reduced precision, a
    numerical guarantee or arithmetic its library does not report. The portable body refuses or runs those."""
    contract = problem.contract
    if problem.epilogue is not Epilogue.NONE:
        raise Declined(f"{who} has no {problem.epilogue} epilogue")
    if problem.precision not in (Compute.EXACT, Compute.STRICT):
        raise Declined(f"{who} has no {problem.precision} precision contract")
    if contract.reproducibility is not Reproducibility.NATIVE or contract.invariance or problem.arithmetic is not None:
        raise Declined(f"{who} guarantees the arithmetic of the device, and the call asks for more")


def _discarding(prepared: Callable[[], Matrix] | Callable[[], Tensor]) -> Callable[[], None]:
    """What a prepared product of a vendor module runs, which returns its result, as a body returns nothing."""

    def run() -> None:
        prepared()

    return run


def _no_body(refused: Declined, target: Target) -> NoCandidate:
    """The refusal of a product that no body took, as `lib.matmul` raises it: by name of the pin that limited the call
    where there is one, else the reasons of the bodies."""
    if (pin := _pinned()) is not None:
        return LibraryTargetError(f"lib.matmul={pin}", target.arch, str(refused), "use lib.mode=auto")
    return NoCandidate(str(refused))


def _prepared_neural_engine(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    _native(problem, "the NPU")
    return _discarding(npu.prepare(operands.a, operands.b, operands.out, stream=stream))


@multiplied.on(Apple, label="npu", prepare=_prepared_neural_engine)
def neural_engine(operands: Operands, problem: Problem, stream: Stream | None) -> None:
    """The Neural Engine beside the GPU, for a float16 product too large for the GPU alone to be as fast."""
    _prepared_neural_engine(operands, problem, stream)()


def _prepared_mps(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    _native(problem, "MPS")
    return _discarding(mps.prepare(operands.a, operands.b, operands.out, stream=stream))


@multiplied.on(Apple, label="mps", prepare=_prepared_mps)
def metal_performance_shaders(operands: Operands, problem: Problem, stream: Stream | None) -> None:
    """MPS's matrix multiplication, for float16 and float32."""
    _prepared_mps(operands, problem, stream)()


def _prepared_graph(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    _native(problem, "MPSGraph")
    if problem.dtypes != (bf16, bf16, bf16):
        raise Declined("MPSGraph takes the product of bfloat16 matrices; MPS takes float16 and float32 ones")
    return _discarding(mpsgraph.prepare(operands.a, operands.b, operands.out, stream=stream))


@multiplied.on(Apple, label="mpsgraph", prepare=_prepared_graph)
def metal_graph(operands: Operands, problem: Problem, stream: Stream | None) -> None:
    """MPSGraph's compiled product, for bfloat16, which MPS has no type for: it is no faster than MPS in float16 or
    float32, and in float16 twice as slow (roadmap/05-profiling/product-schedules.md#apple-matmul-table)."""
    _prepared_graph(operands, problem, stream)()


@overload
def matmul[S: fp](
    a: Matrix[S],
    b: Matrix[S],
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector[S] | None = None,
    out: None = None,
    options: LibOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Matrix[S]: ...
@overload
def matmul[A: fp, B: fp](
    a: Matrix[A],
    b: Matrix[B],
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector[fp] | None = None,
    out: None = None,
    options: LibOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Matrix[fp]: ...
@overload
def matmul[A: fp, B: fp, Y: fp](
    a: Matrix[A],
    b: Matrix[B],
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector[Y] | None = None,
    out: Matrix[Y],
    options: LibOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Matrix[Y]: ...
@overload
def matmul[S: fp](a: Tensor[S], b: Tensor[S], *, out: None = None) -> Tensor[S]: ...
@overload
def matmul[S: fp, Y: fp](a: Tensor[S], b: Tensor[S], *, out: Tensor[Y]) -> Tensor[Y]: ...
@held
@retained
def matmul(
    a: Tensor,
    b: Tensor,
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector | None = None,
    out: Tensor | None = None,
    options: LibOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Tensor:
    """a @ b with an optional fused epilogue, enqueued on the current stream. Allocates `out` when it is not given, in
    the type that holds both inputs (the type itself for two equal ones). Two stacks, tensors of more than two axes
    with the same leading ones, multiply matrix by matrix, with no epilogue or option."""
    if not (_plane(a) and _plane(b) and (out is None or _plane(out))):
        given = (Compute(precision), epilogue, bias, options, requirement)
        if given != (Compute.EXACT, Epilogue.NONE, None, None, None):
            raise TypeError("matmul of stacks takes no precision, epilogue, bias, options or requirement")
        return _stacks(a, b, out)
    device = _call_device(a, b, bias, out)
    stream = current_stream.get() or device.default_stream
    require_stream_owner(stream.device, device)
    shape = product_shape(a, b, out)
    precision = Compute(precision)
    held = _read_types(a, b, device.target)[2]
    left, right = _multiplied(a, device), _multiplied(b, device)
    result = out if out is not None else device._empty(held, shape[0], shape[1])
    _refuse_bias(bias, result)
    if precision.reduced:
        caller = sys._getframe(3)  # the body, `retained`, `held`, then the caller
        _warn_reduced_accumulation(precision, device.target.arch, Span(caller.f_code.co_filename, caller.f_lineno, 1))
    dtypes = (left.dtype, right.dtype, result.dtype)
    problem = _matmul_problem(left, right, dtypes, device.target, precision, epilogue, options, requirement)
    problem = dispatcher(device.target).resolved(problem)
    try:
        multiplied(Operands(left, right, result, bias), problem, stream)
    except Declined as refused:
        raise _no_body(refused, device.target) from refused
    return result


@value
class MatmulPlan:
    """A product made ready to run again: the body that is fastest for it is chosen, and what that body builds on every
    call (a vendor kernel and its matrix descriptors, a compiled graph, a Neural Engine program and its surfaces, a krn
    kernel with its launch geometry) is built once. `plan()` queues the product on the stream the plan was made on and
    returns `out`; it reads and writes the tensors as they are when it runs, so a loop that changes them in place
    multiplies the new values. A plan is for one thread at a time."""

    out: Tensor
    algorithm: str
    run: Callable[[], None]

    def __call__(self) -> Tensor:
        self.run()
        return self.out


@retained
def plan_matmul(
    a: Matrix,
    b: Matrix,
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector | None = None,
    out: Matrix | None = None,
    options: LibOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> MatmulPlan:
    """The product `matmul(a, b, ...)` of these tensors as a plan (`MatmulPlan`) that runs it again with none of the
    work of a call: the problem made, the body chosen and measured, the library's objects built. Making the plan runs
    the product once, which is how the fastest body is chosen. Operands of a type no matrix unit multiplies as it is
    stored (fp8 and narrower on an Apple GPU, the fp6 and fp4 types) are refused: a plan holds no conversion."""
    device = _call_device(a, b, bias, out)
    stream = current_stream.get() or device.default_stream
    require_stream_owner(stream.device, device)
    if not (_plane(a) and _plane(b)):
        raise ValueError(f"plan_matmul requires two matrices, got {a.shape} and {b.shape}")
    shape = product_shape(a, b, out)
    if _widened(a.dtype, device.target) or _widened(b.dtype, device.target):
        raise NoCandidate(f"a plan multiplies its operands as they are stored, and {a.dtype} by {b.dtype} widens first")
    result = out if out is not None else device._empty(product_type(a.dtype, b.dtype), shape[0], shape[1])
    _refuse_bias(bias, result)
    dtypes = (a.dtype, b.dtype, result.dtype)
    problem = _matmul_problem(a, b, dtypes, device.target, Compute(precision), epilogue, options, requirement)
    problem = dispatcher(device.target).resolved(problem)
    operands = Operands(a, b, result, bias)
    try:
        run, algorithm = multiplied.plan_with_label(operands, problem, stream)
    except Declined as refused:
        raise _no_body(refused, device.target) from refused
    return MatmulPlan(out=result, algorithm=algorithm, run=run)


def _plane(x: Tensor) -> TypeGuard[Matrix]:
    """Whether a tensor is one matrix; with more axes it is a stack of them."""
    return len(x.shape) == 2


STACK_TYPES = (f16, bf16, f32, f64)


def _stacks(a: Tensor, b: Tensor, out: Tensor | None) -> Tensor:
    """Enqueue one batched product over the leading axes the operands share."""
    device = _call_device(a, b, out)
    stream = current_stream.get() or device.default_stream
    require_stream_owner(stream.device, device)
    shape = product_shape(a, b, out)
    dtype = out.dtype if out is not None else a.dtype
    if a.dtype is not b.dtype or a.dtype not in STACK_TYPES or dtype not in (a.dtype, acc(a.dtype)):
        raise TargetError(
            f"a product of {name_of(a.dtype)} and {name_of(b.dtype)} stacks into {name_of(dtype)}",
            device.target.arch,
            "batched operands must share float16, bfloat16, float32 or float64 "
            "and use their input or accumulator dtype for output",
            "convert the operands or choose a matching output dtype",
        )
    result = out if out is not None else device._empty(a.dtype, *shape)
    if all(shape):
        stacked(a, b, result)
    return result


@General
def stacked(a: Tensor, b: Tensor, out: Tensor) -> None:
    """Tile all matrices in one launch. The leading axes collapse into a batch view."""
    batches = prod(a.shape[:-2])
    rows, inner = a.shape[-2:]
    cols = b.shape[-1]
    high, wide, step = _fitted(rows, cols, inner)
    left, right = a.reshape(batches, rows, inner), b.reshape(batches, inner, cols)
    result = out.reshape(batches, rows, cols)
    count = batches * ceildiv(rows, high) * ceildiv(cols, wide)
    for first, grid in launches(count, a.device.adapter.limits.max_grid):
        lib_kernels.batched_matmul[grid, high, wide, step](left, right, result, first)


def _fitted(rows: int, cols: int, inner: int) -> tuple[int, int, int]:
    """The rows, columns and depth of a stacked product's tile.

    It is 16 by 16 by 16 cut to the matrices, its columns widened while it holds 256 values. A block of one lane works
    its whole tile, so the fixed tile made a CPU's 1,024 products of 1 by 1,024 and 1,024 by 1 256 times their work,
    3.4 ms on the M4 Pro against 0.20 fitted, and those of 1 by 1 and 1 by 1,024 65,536 blocks of one step, 3.4 ms
    against 0.18. The Apple GPU's took 2.0 to 2.8 ms against 0.72 to 1.0, and shapes the fixed tile fits keep it."""
    side = lib_kernels.PRODUCT_TILE
    high = min(side, 1 << (rows - 1).bit_length())
    return high, min(side * side // high, 1 << (cols - 1).bit_length()), min(side, 1 << (inner - 1).bit_length())


@stacked.on(NV)
def cublas_batch(a: Tensor, b: Tensor, out: Tensor) -> None:
    """cuBLAS's strided batch."""
    cublas.multiply(a, b, out, a.device.launch_stream())


def _widened(dtype: type[FloatingPoint], target: Target) -> bool:
    """Whether a product on `target` reads an operand of `dtype` after widening it: no library and no matrix unit
    multiplies an element of fewer than 8 bits, nor of 8 bits on an Apple GPU, and each value of one is exact in f16."""
    return dtype in NARROW or (isinstance(target, Apple) and dtype in EIGHT)


def _read_types(a: Matrix, b: Matrix, target: Target) -> tuple[type[fp], type[fp], type[fp]]:
    """The types a product of `a` and `b` reads its operands in and holds its result in: a widened operand is read as
    f16, and the product is then held in f32."""
    left, right = (f16 if _widened(x.dtype, target) else x.dtype for x in (a, b))
    held = product_type(a.dtype, b.dtype) if (left, right) == (a.dtype, b.dtype) else f32
    return left, right, held


def _multiplied(x: Matrix, device: Device) -> Matrix:
    """`x` as a product reads it: widened into a new f16 matrix on the device where `_widened` says so."""
    if not _widened(x.dtype, device.target):
        return x
    rows, columns = x.shape
    warnings.warn(
        f"matmul widens {rows * columns} {name_of(x.dtype)} elements into a new f16 matrix of {2 * rows * columns} "
        f"bytes: no library and no matrix unit on {device.target.arch} multiplies one as it is stored",
        PerformanceWarning,
        stacklevel=4,
    )
    wide = device._empty(f16, rows, columns)
    with device:  # a library call runs where its input lives, whatever scope its caller is in
        lib_kernels.widened(x, wide)
    return wide


@retained
def explain_matmul[A: fp, B: fp](
    a: Matrix[A],
    b: Matrix[B],
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    out: Tensor | None = None,
    options: LibOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Realized:
    """What `matmul` with these arguments would run and guarantee, planned without enqueuing anything. The bias is left
    out: choosing a candidate never reads it, and explaining builds no plan. `out` is read for its type alone, which
    changes the body: an FP8 product into f32 runs where one into FP8 does not."""
    device = _call_device(a, b, out)
    product_shape(a, b, out)
    left, right, held = _read_types(a, b, device.target)
    dtypes = (left, right, held if out is None else out.dtype)
    problem = _matmul_problem(a, b, dtypes, device.target, Compute(precision), epilogue, options, requirement)
    dispatch = dispatcher(device.target)
    held = Operands(a, b, a)  # the tensors say where the call is; the result's type is the problem's
    if (label := multiplied.label(held, dispatch.resolved(problem), None)) not in ("", multiplied.own):
        return dispatch.named(problem, label)
    return dispatch.realized(MatmulCandidate, problem)


@overload
def spmv[A: fp, X: fp](
    matrix: Rows[A] | Coo[A], x: Vector[X], *, out: None = None, options: LibOptions | None = None
) -> Vector[fp]: ...
@overload
def spmv[A: fp, X: fp, Y: fp](
    matrix: Rows[A] | Coo[A], x: Vector[X], *, out: Vector[Y], options: LibOptions | None = None
) -> Vector[Y]: ...
@retained
def spmv(matrix: Rows | Coo, x: Vector, *, out: Vector | None = None, options: LibOptions | None = None) -> Vector:
    """matrix @ x for a sparse matrix of any format, enqueued on the current stream. Allocates `out` when not given."""
    device = _call_device(matrix.values, x, out)
    stream = current_stream.get() or device.default_stream
    require_stream_owner(stream.device, device)
    result = out if out is not None else device._empty(product_type(matrix.values.dtype, x.dtype), int(matrix.rows))
    shape = (int(matrix.rows), int(matrix.columns), matrix.values.shape[0])
    problem = Problem(
        Op.SPMV,
        (matrix.values.dtype, x.dtype, result.dtype),
        shape,
        options or LibOptions.of(device.target),
        layout=type(matrix).__name__,
    )
    dispatcher(device.target).launch(SpmvCandidate, problem, SpmvOperands(matrix, x, result), stream)
    return result


@overload
def spmm[A: fp, X: fp](
    matrix: Rows[A] | Coo[A] | NM[A, N2M4], x: Matrix[X], *, out: None = None, options: LibOptions | None = None
) -> Matrix[fp]: ...
@overload
def spmm[A: fp, X: fp, Y: fp](
    matrix: Rows[A] | Coo[A] | NM[A, N2M4], x: Matrix[X], *, out: Matrix[Y], options: LibOptions | None = None
) -> Matrix[Y]: ...
@retained
def spmm(matrix: Rows | Coo | NM, x: Matrix, *, out: Matrix | None = None, options: LibOptions | None = None) -> Matrix:
    """matrix @ x for a sparse matrix of any format or a 2:4 `NM` matrix, and a dense matrix, enqueued on the current
    stream. The 2:4 product writes f32, whatever its operands."""
    device = _call_device(matrix.values, x, out)
    stream = current_stream.get() or device.default_stream
    require_stream_owner(stream.device, device)
    layout = type(matrix).__name__
    dtype = f32 if layout == "NM" else product_type(matrix.values.dtype, x.dtype)
    result = out if out is not None else device._empty(dtype, int(matrix.rows), x.shape[1])
    shape = (int(matrix.rows), int(matrix.columns), prod(matrix.values.shape), x.shape[1])
    problem = Problem(
        Op.SPMM,
        (matrix.values.dtype, x.dtype, result.dtype),
        shape,
        options or LibOptions.of(device.target),
        layout=layout,
    )
    dispatcher(device.target).launch(SpmmCandidate, problem, SpmmOperands(matrix, x, result), stream)
    return result
