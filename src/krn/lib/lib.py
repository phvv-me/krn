"""One call reaches the best implementation on the machine: a vendor library or one of our kernels.

The root `lib` names this dispatch module; the dense and sparse algebra it routes to is the package `krn.la`.

    lib.matmul(a, b, epilogue=Epilogue.BIAS_GELU, bias=bias)
    lib.spmv(csr, x)

A sparse matrix is a struct of dense tensors (`krn.la.sparse`), and a vendor sparse library is one more candidate
next to our kernels, which run every format.

Candidates are classes in vendor adapter modules (`lib_cublaslt`, `lib_cusparse`, `lib_mps`, `lib_ours`), imported by
name when the machine lists their library, or when it is NVIDIA, whose wheels the loader cannot see. A library whose
adapter is planned gets a `Planned` candidate that refuses by name. A candidate that cannot run says why in
`unavailable` or `refusal`, and one that finds out only
while planning raises `Declined`. A `contender` is a variant (one cuSPARSE algorithm, one of our two SpMV kernels) that
no static order picks and the tuner times against the leaders on the caller's own operands.

Use krn.configure(lib=krn.Lib(mode="ours", matmul="vendor", tune="off")) or krn.config.lib.matmul.
Each dispatch reads the current immutable snapshot; library filters have no environment form.
"""

import asyncio
import logging
import os
import sys
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from math import prod
from threading import Thread
from typing import TYPE_CHECKING, overload

from .._devices.access import require_stream_owner
from .._internals.dataclass import node
from ..cache.tuning import TuningDb as TuningDb
from ..compiler.arithmetic_spec import ArithmeticSpec
from ..compiler.contract import NumericContract, Reproducibility
from ..compiler.envelope import Envelope
from ..compiler.performance import warn_once
from ..compiler.resolve import OperationRequirement, Realized, resolve
from ..errors import PrecisionWarning, Span, TargetError
from ..facts.targets import Target, all_targets
from ..frontend.memory import Matrix, Tensor, Vector
from ..hw.system import System
from ..runtime.api import Device, Stream, current_stream, default_device, place
from ..runtime.settings import Settings, current_settings, retained
from ..types.numbers.floating import FloatingPoint, f32, f64, fp, name_of, product_type

if TYPE_CHECKING:
    from ..la.sparse import N2M4, NM, Coo, Rows

from . import lib_cublaslt, lib_cusparse, lib_mps, lib_ours
from .candidates import (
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

log = logging.getLogger(__name__)
TUNE_MILLISECONDS = 20.0  # the length of one timed window of the tuner
TUNE_WINDOWS = 4


# The vendor libraries a target must list in `Target.libraries` to use: a library outside this set has no vendor limit.
VENDOR_LIBRARIES = frozenset({"cublaslt", "cusparse", "hipblaslt", "mps", "mkl", "onednn"})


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
    measuring: list[Thread] = field(default_factory=list)
    measurements: list[Measurement] = field(default_factory=list)
    failed: BaseException | None = None  # a measuring thread's failure, raised on the caller's next launch
    choices: dict[tuple[type[Candidate], Problem], Choice] = field(default_factory=dict)
    declined: dict[tuple[type[Candidate], Problem], dict[str, str]] = field(default_factory=dict)
    scope: NumericContract = field(default_factory=NumericContract)
    streams: weakref.WeakSet[Stream] = field(default_factory=weakref.WeakSet)  # the streams launches have used so far

    def launch[O: OperationOperands](
        self, kind: type[Candidate[O]], problem: Problem, operands: O, stream: Stream
    ) -> None:
        """Choose, then enqueue on `stream`; a candidate that declines while planning is skipped from then on."""
        if (failure := self.failed) is not None:
            self.failed = None
            raise failure
        problem = self.resolved(problem)
        layout: list[str] = []
        try:
            self._launch(kind, problem, operands, stream, layout)
        finally:
            for name in layout:  # a decline for these operands' layout does not hold for the next call's
                self.declined.get((kind, problem), {}).pop(name, None)

    def _launch[O: OperationOperands](
        self, kind: type[Candidate[O]], problem: Problem, operands: O, stream: Stream, layout: list[str]
    ) -> None:
        while True:
            candidate = self.choose(kind, problem, capturing=stream.capturing, operands=operands)
            streams = len(self.streams | {stream})
            self._refuse_streams(candidate, problem, streams)  # refuses before anything is enqueued
            if problem.arithmetic is not None:
                self._effective(candidate, problem)  # refuses before anything is enqueued
            try:
                candidate.run(problem, operands, stream)
            except Declined as reason:
                if isinstance(reason, LayoutDeclined):
                    layout.append(candidate.name)
                self.declined.setdefault((kind, problem), {})[candidate.name] = str(reason)
                self.choices.pop((kind, problem), None)
                log.info("lib: %s declined %s: %s", candidate.name, problem.op, reason)
            else:
                self.streams.add(stream)  # counted only once it has enqueued, so a refused launch leaves no trace
                return

    def resolved(self, problem: Problem) -> Problem:
        """The problem whose requirement is what the scope and that requirement realize together, so every candidate,
        cache key and adapter reads one contract."""
        realized = resolve(self.scope, problem.requirement)
        request = problem.requirement or OperationRequirement()
        return replace(
            problem,
            requirement=replace(request, reproducibility=realized.guarantee, invariance=realized.invariance),
        )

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
    ) -> Candidate[O]:
        """Capability check, the user's filter, the measured winner, then the static preference of the target.

        kind: the class of candidates that run the operation (`MatmulCandidate`, `SpmvCandidate`, `SpmmCandidate`).
        """
        problem = self.resolved(problem)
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
        self.seen[choice.key] = seen = self.seen.get(choice.key, 0) + 1
        if (
            operands is not None
            and len(eligible) > 1
            and not capturing
            and not _bit_exact(problem.contract.reproducibility)  # timings differ between runs, so the winner would too
            and (self.tune == "eager" or (self.tune == "lazy" and seen == 8))
        ):
            contest = [*pool, *(c for c in eligible if c.contender)]
            thread = Thread(target=self._measured, args=(choice.key, problem, contest, operands), daemon=True)
            self.measuring.append(thread)
            thread.start()  # the caller never waits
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
            # a graph capture filters a candidate out of `eligible` without disqualifying it, so only `choice` decides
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
            f"{self.fingerprint}|{self.target.arch}|{problem.op}|{names}|{shape}|{problem.layout}|{problem.epilogue}"
            f"|{problem.contract.key}|{problem.arithmetic}"
        )
        return Choice(self.candidates, order, tuple(eligible), tuple(pool), key)

    def _measured[O: OperationOperands](
        self, key: str, problem: Problem, contest: Sequence[Candidate[O]], operands: O
    ) -> None:
        """`_measure` on the thread `choose` starts. A failure would die with that thread, so it is kept instead, and
        the caller's thread raises it, with the traceback the measuring thread recorded, at its next launch."""
        try:
            self._measure(key, problem, contest, operands)
        except BaseException as error:
            log.exception("lib: a measurement of %s failed on its thread", problem.op)
            self.failed = error

    def _measure[O: OperationOperands](
        self, key: str, problem: Problem, contest: Sequence[Candidate[O]], operands: O
    ) -> None:
        """Time the contest, the static choice first, on a private stream outside any capture; persist the winner and
        keep a record of every timing with its algorithm and numerical policy."""
        times = asyncio.run(self._time_all(problem, contest, operands))
        algorithms = {c.name: c.algorithm(problem, operands) for c in contest if c.name in times}
        self.measurements += [
            Measurement(key, algorithms[name], problem.contract.key, ms) for name, ms in times.items()
        ]
        if not (contest := [c for c in contest if c.name in times]):
            return  # every candidate declined; the call itself raises when it runs
        best = min(contest, key=lambda c: times[c.name])
        if times[best.name] > 0.9 * times[contest[0].name]:
            best = contest[0]  # within 10 percent is noise: keep the static preference of the target
        self.tuning.put(key, best.name, self._envelope(best, problem, best.name).key)
        log.info("lib: %s %s -> %s %s", problem.op, problem.bucket, best.name, times)

    async def _time_all[O: OperationOperands](
        self, problem: Problem, contest: Sequence[Candidate[O]], operands: O
    ) -> dict[str, float]:
        device = default_device()
        stream = device.stream()
        with stream:  # the private output is allocated in this stream's order, which a device with ordered memory needs
            operands = operands.private(device)
        times: dict[str, float] = {}
        # The candidate timed first reads slow on tiny products (measured: 42 us for a 12 us kernel), so a second
        # sweep in the opposite order gives every candidate a turn that is not the first.
        for sweep in (list(contest), list(reversed(contest))):
            for candidate in sweep:
                if (milliseconds := await self._window(candidate, problem, operands, stream)) is not None:
                    times[candidate.name] = min(milliseconds, times.get(candidate.name, milliseconds))
        return times

    async def _window[O: OperationOperands](
        self, candidate: Candidate[O], problem: Problem, operands: O, stream: Stream
    ) -> float | None:
        """Milliseconds per call of the best timed window of a candidate, or None if it declines the problem. A refusal
        of the candidate's own kernel while it is timed is a decline too: one contender that cannot run the problem
        leaves the contest to the others, and an exception would end the whole measurement without a winner."""
        try:
            candidate.run(problem, operands, stream)  # warm-up: plans and workspaces stay out of the timing
        except (Declined, TargetError) as reason:
            log.info("lib: %s declined %s while timing: %s", candidate.name, problem.op, reason)
            return None
        begin = stream.record()
        candidate.run(problem, operands, stream)
        probe = stream.record()
        await probe
        repeats = min(max(int(TUNE_MILLISECONDS / max(probe.elapsed_since(begin), 1e-3)), 10), 2000)
        windows = []
        for _ in range(TUNE_WINDOWS):
            begin = stream.record()
            for _ in range(repeats):
                candidate.run(problem, operands, stream)
            end = stream.record()
            await end
            windows.append(end.elapsed_since(begin) / repeats)
        return min(windows[1:])  # the first window lets the clocks ramp up; the host adds noise to the others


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
    machine = System.detect()
    listed: list[Candidate] = [*lib_ours.CANDIDATES]  # each adapter lists its instances
    if "MetalPerformanceShaders" in machine.libraries:
        listed += lib_mps.CANDIDATES
    if "cublaslt" in target.libraries:
        listed += lib_cublaslt.CANDIDATES
    if "cusparse" in target.libraries:
        listed += lib_cusparse.CANDIDATES
    # a planned candidate is refused by name when the machine lists its library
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


def _matmul_problem[A: fp, B: fp](
    a: Matrix[A],
    b: Matrix[B],
    dtype: type[FloatingPoint],
    target: Target,
    precision: Compute,
    epilogue: Epilogue,
    options: LibOptions | None,
    requirement: OperationRequirement | None,
) -> Problem:
    problem = Problem(
        Op.MATMUL,
        (a.dtype, b.dtype, dtype),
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
@retained
def matmul(
    a: Matrix,
    b: Matrix,
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    bias: Vector | None = None,
    out: Matrix | None = None,
    options: LibOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Matrix:
    """a @ b with an optional fused epilogue, enqueued on the current stream. Allocates `out` when it is not given,
    in the type that holds both inputs (the type itself for two equal ones).

    precision="exact" (the default) runs each routine's own arithmetic, with no warning. "strict" asks for full input
    precision and accumulation. "tf32" and "emulated" are explicit operation choices, never library defaults. On
    float64 operands "emulated" runs cuBLASLt's FP64 emulation on NVIDIA Ampere and newer, with the mantissa control of
    `options.mantissa_bits` (0 for the library's dynamic control). An unsupported choice raises TargetError instead of
    falling through to a different computation.
    requirement strengthens the scope's reproducibility for this call only; a weaker one raises SettingError.
    """
    device = _call_device(a, b, bias, out)
    stream = current_stream.get() or device.default_stream
    require_stream_owner(stream.device, device)
    precision = Compute(precision)
    result = out if out is not None else device._empty(product_type(a.dtype, b.dtype), a.shape[0], b.shape[1])
    problem = _matmul_problem(a, b, result.dtype, device.target, precision, epilogue, options, requirement)
    if precision.reduced:  # after the refusals, so a mode a target cannot run is refused without a warning first
        caller = sys._getframe(2)  # frame 1 is the retained wrapper; the user's call is frame 2
        _warn_reduced_accumulation(precision, device.target.arch, Span(caller.f_code.co_filename, caller.f_lineno, 1))
    operands = Operands(a, b, result, bias)
    dispatcher(device.target).launch(MatmulCandidate, problem, operands, stream)
    return result


@retained
def explain_matmul[A: fp, B: fp](
    a: Matrix[A],
    b: Matrix[B],
    *,
    precision: Precision = Compute.EXACT,
    epilogue: Epilogue = Epilogue.NONE,
    options: LibOptions | None = None,
    requirement: OperationRequirement | None = None,
) -> Realized:
    """What `matmul` with these arguments would run and guarantee, planned without enqueuing anything. The bias is
    left out: choosing a candidate never reads it, and explaining builds no plan. The result type is the one `matmul`
    allocates for these inputs."""
    device = _call_device(a, b)
    problem = _matmul_problem(
        a, b, product_type(a.dtype, b.dtype), device.target, Compute(precision), epilogue, options, requirement
    )
    return dispatcher(device.target).realized(MatmulCandidate, problem)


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
