import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Literal

from ... import tracing
from ...compiler.arithmetic_spec import ArithmeticSpec
from ...compiler.contract import NumericContract, Reproducibility
from ...compiler.enums import Family
from ...compiler.envelope import Envelope
from ...compiler.resolve import OperationRequirement, Realized, resolve
from ...enums import Mode
from ...errors import TargetError
from ...facts.targets import Target, all_targets
from ...hw.devices.base import Adapter
from ...hw.system import System
from ...lang.nv import cublaslt, cusparse
from ...runtime.api import Stream
from ...runtime.settings import Settings, current_settings
from ...structure import Decision, Structure
from ...types.numbers.floating import name_of
from ..candidates import (
    Candidate,
    Declined,
    LayoutDeclined,
    LibraryTargetError,
    NoCandidate,
    Op,
    OperationOperands,
    Problem,
)
from .choice import Choice
from .ours.dense import Ours
from .ours.nm import OursSpmmNm
from .ours.spmm import OursRows, OursSpmm
from .ours.spmv import OursSpmv
from .work import product_seconds

OURS: tuple[Candidate, ...] = (Ours(), OursSpmv(), OursSpmm(), OursSpmmNm(), OursRows())
log = logging.getLogger(__name__)
_snapshots: dict[str, Settings] = {}


@dataclass(slots=True)
class Dispatcher:
    """The candidates of one target, and the one that runs each problem under the scope's contract."""

    target: Target
    candidates: Mapping[Op, Sequence[Candidate]]
    mode: Mode
    per_op: Mapping[Op, Mode]
    adapter: Adapter | None = None
    choices: dict[tuple[type[Candidate], Problem], Choice] = field(default_factory=dict)
    declined: dict[tuple[type[Candidate], Problem], dict[str, str]] = field(default_factory=dict)
    scope: NumericContract = field(default_factory=NumericContract)
    resolutions: dict[Problem, Problem] = field(default_factory=dict)

    def _accepted[O: OperationOperands](
        self, kind: type[Candidate[O]], problem: Problem, order: tuple[str, ...]
    ) -> Choice:
        """The choice for `problem`: the candidates of `kind` that take it and the mode leaves, by the rules."""
        refused = self._refusals(kind, problem)
        mode = self.per_op.get(problem.op, self.mode)
        library = self._served(mode, problem)
        wanted = [c for c in self.candidates[problem.op] if isinstance(c, kind) and refused[c.name] is None]
        if not wanted and problem.precision.reduced:
            raise self._no_precision(problem, refused)
        eligible = [c for c in wanted if mode is Mode.AUTO or c.origin.value == mode.value or c.name == library]
        if not eligible:
            raise self._nothing(problem, mode, refused, wanted)
        static = sorted(eligible, key=lambda c: order.index(c.name) if c.name in order else len(order))
        pool, policy = self._ruled(static, problem, planned=False)
        plans, plan_policy = self._ruled(static, problem, planned=True)
        return Choice(self.candidates, order, pool, plans, policy, plan_policy)

    def _choice[O: OperationOperands](self, kind: type[Candidate[O]], problem: Problem) -> Choice:
        """The choice for `problem`, made once, and again when the candidates or the target's order change."""
        order = self.target.library_preference.get(problem.op, ())
        choice = self.choices.get((kind, problem))
        if choice is None or choice.candidates is not self.candidates or choice.order != order:
            choice = self.choices[kind, problem] = self._accepted(kind, problem, order)
        return choice

    def _effective(self, candidate: Candidate, problem: Problem) -> ArithmeticSpec:
        """The arithmetic the route realizes under the process environment.

        An explicit arithmetic request that it does not confirm, by a different value or by an unknown one, is
        refused, and the message names the environment."""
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

    def _envelope(self, candidate: Candidate, problem: Problem) -> Envelope:
        """The live values of this call that its bits depend on.

        The dispatcher holds no device, so the toolchain and driver read "not probed". A launch that promises its bits
        takes the target's static choice, never a measured one."""
        return Envelope(
            algorithm=candidate.name,
            target=self.target.arch,
            compiler="not probed",
            driver="not probed",
            library=candidate.library_version(),
            workspace_bytes=problem.options.workspace_bytes,
            threads=problem.options.threads,
            lanes=0,
            tuning="static",
        )

    def _launch[O: OperationOperands](
        self, kind: type[Candidate[O]], problem: Problem, operands: O, stream: Stream, layout: list[str]
    ) -> None:
        while True:
            candidate = self.captured(kind, problem, operands) if stream.capturing else self.choose(kind, problem)
            self.admit(candidate, problem)
            try:
                if tracing.active():
                    with tracing.observe("candidate", problem.op, self.target.arch, candidate.name, (Declined,)):
                        candidate.run(problem, operands, stream)
                else:
                    candidate.run(problem, operands, stream)
            except Declined as reason:
                if isinstance(reason, LayoutDeclined):
                    layout.append(candidate.name)
                self.declined.setdefault((kind, problem), {})[candidate.name] = str(reason)
                self.choices.pop((kind, problem), None)
                log.info("dispatch: %s declined %s: %s", candidate.name, problem.op, reason)
            else:
                return

    def _no_precision(self, problem: Problem, refused: Mapping[str, str | None]) -> TargetError:
        """The refusal of a reduced precision that no candidate implements on the target."""
        return TargetError(
            f"matmul precision={problem.precision}",
            self.target.arch,
            "; ".join(f"{name}: {reason}" for name, reason in refused.items())
            or "no library implements this precision",
            "use precision=Compute.STRICT or select a target and library that implement this precision",
        )

    def _nothing(
        self, problem: Problem, mode: Mode, refused: Mapping[str, str | None], wanted: Sequence[Candidate]
    ) -> NoCandidate:
        """The refusal of a problem that no candidate runs under `mode`, with each one's reason."""
        reasons = [f"{name}: {why}" for name, why in refused.items() if why]
        excluded = [f"dispatch.mode={mode} excludes {', '.join(c.name for c in wanted)}"] if wanted else []
        message = f"{problem.op}: " + "; ".join([*reasons, *excluded])
        if mode is Mode.AUTO:
            return NoCandidate(message)
        alternatives = ", ".join(c.name for c in wanted) or "ours with a supported dtype and layout"
        return LibraryTargetError(
            f"dispatch.{problem.op}={mode}",
            self.target.arch,
            message,
            f"use dispatch.mode=auto; available alternatives: {alternatives}",
        )

    def _refusals(self, kind: type[Candidate], problem: Problem) -> dict[str, str | None]:
        """Why each candidate of `kind` leaves `problem`, by name, and None for one that takes it."""
        declined = self.declined.get((kind, problem), {})
        return {
            c.name: declined.get(c.name)
            or c.unavailable(self.target)
            or (
                f"{c.name} has no {problem.precision} precision contract"
                if problem.precision not in c.precisions
                else None
            )
            or c.contract_refusal(problem.contract)
            or c.refusal(problem, self.target)
            for c in self.candidates[problem.op]
            if isinstance(c, kind)
        }

    def _ruled(
        self, static: Sequence[Candidate], problem: Problem, *, planned: bool
    ) -> tuple[tuple[Candidate, ...], str]:
        """`static`, the candidates in the target's static order, by their measured routes' seconds.

        The seconds are the problem's as a call or as a plan, and the static order stands where the device or one of
        the candidates has no route."""
        if self.adapter is None or problem.op is not Op.MATMUL or _bit_exact(problem.contract.reproducibility):
            return tuple(static), "target preference"
        costs = product_seconds(self.adapter, problem, planned=planned)
        if any(c.name not in costs for c in static):
            return tuple(static), "target preference"
        return tuple(sorted(static, key=lambda c: costs[c.name])), "measured route times"

    def _served(self, mode: Mode, problem: Problem) -> str:
        """The library `mode` names, refused by name where the target's vendor does not serve it."""
        library = "cublaslt" if mode is Mode.CUBLAS else mode.value
        if mode not in (Mode.AUTO, Mode.OURS, Mode.VENDOR) and library not in self.target.libraries:
            served = ", ".join(sorted({t.vendor for t in all_targets() if library in t.libraries}))
            alternatives = ", ".join(self.target.library_preference.get(problem.op, ("ours",)))
            raise LibraryTargetError(
                f"dispatch.{problem.op}={mode}",
                self.target.arch,
                f"{library} supports {served} targets, not {self.target.vendor}",
                f"use dispatch.mode=auto or one of {alternatives}",
            )
        return library

    def admit(self, candidate: Candidate, problem: Problem) -> None:
        """Refuse a launch of `candidate` that does not confirm the arithmetic the call asks for (`_effective`)."""
        if problem.arithmetic is not None:
            self._effective(candidate, problem)

    def captured[O: OperationOperands](self, kind: type[Candidate[O]], problem: Problem, operands: O) -> Candidate[O]:
        """The candidate that runs `problem` while a graph is captured: a call's first that enqueues there."""
        pool = self._choice(kind, problem).pool
        for candidate in pool:
            if candidate.capturable(problem, operands):
                return candidate
        names = ", ".join(c.name for c in pool)
        raise NoCandidate(f"{problem.op}: {names} cannot enqueue while a graph is captured; run once before")

    def choose[O: OperationOperands](self, kind: type[Candidate[O]], problem: Problem) -> Candidate[O]:
        """The candidate that runs `problem` as a call: the first capable one the mode leaves, by the rules.

        Rules order them by the least seconds of their measured routes on the device (`krn.hw.routes`) where every
        one has a route for the problem, else by the target's static preference. Nothing is timed, so one problem takes
        one candidate in every process.

        kind: the class of candidates that run the operation (`MatmulCandidate`, `SpmvCandidate`, `SpmmCandidate`).
        problem: as `resolved` gives it, which every caller has done.
        """
        return self._choice(kind, problem).pool[0]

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

    def decision(
        self,
        kind: type[Candidate],
        problem: Problem,
        inputs: tuple[Structure, ...],
        algorithm: str,
        bodies: tuple[str, ...] = (),
        *,
        route: Literal["call", "plan", "external"] = "call",
    ) -> Decision:
        """Explain a choice using the same eligibility and priority rules as launch."""
        problem = self.resolved(problem)
        mode = self.per_op.get(problem.op, self.mode)
        external = route == "external"
        pool, policy = ((), "target body") if external else self._choice(kind, problem).ranking(planned=route == "plan")
        order = (algorithm,) if external else tuple(c.name for c in pool)
        refused = (
            ()
            if external
            else tuple(
                (name, reason or f"excluded by dispatch mode {mode.value}")
                for name, reason in self._refusals(kind, problem).items()
                if name not in order
            )
        )
        return Decision(
            inputs,
            self.target.arch,
            mode.value,
            problem.op,
            algorithm,
            name_of(problem.dtypes[-1]),
            order,
            refused,
            policy,
            algorithm if external else pool[0].implementation(problem, self.target),
            bodies,
            () if external else (*self.target.adoption(problem.op), *pool[0].parameters(problem, self.target)),
        )

    def named(self, problem: Problem, algorithm: str) -> Realized:
        """What a body of the target's own, which the dispatcher does not list, guarantees for the problem.

        It is the device's arithmetic, under the contract the scope realizes, which a call that asks for more is
        refused by name."""
        problem = self.resolved(problem)
        realized = resolve(self.scope, problem.requirement)
        if realized.guarantee is not Reproducibility.NATIVE:
            raise LibraryTargetError(
                f"dispatch.{problem.op}={algorithm}",
                self.target.arch,
                f"{algorithm} guarantees native, not reproducibility={realized.guarantee}",
                "use dispatch.mode=auto, or run it as ours",
            )
        effective = ArithmeticSpec(family=Family.MATRIX)
        return replace(realized, operation=problem.op, algorithm=algorithm, envelope=None, effective=effective)

    def planned[O: OperationOperands](self, kind: type[Candidate[O]], problem: Problem) -> Candidate[O]:
        """The candidate that runs `problem` as a plan, which pays once the setup a call pays each time."""
        return self._choice(kind, problem).plans[0]

    def realized(self, kind: type[Candidate], problem: Problem) -> Realized:
        """What `choose` would run for the problem and what it guarantees, planned without enqueuing anything.

        A launch that promises its bits also reports the envelope they depend on."""
        problem = self.resolved(problem)
        candidate = self.choose(kind, problem)
        realized = resolve(self.scope, problem.requirement)
        envelope = self._envelope(candidate, problem) if _bit_exact(realized.guarantee) else None
        effective = self._effective(candidate, problem)
        return replace(realized, operation=problem.op, algorithm=candidate.name, envelope=envelope, effective=effective)

    def resolved(self, problem: Problem) -> Problem:
        """The problem under the contract the scope and its own requirement realize together.

        Every candidate, cache key and adapter then reads one contract. The scope is the dispatcher's for good, so
        each problem is resolved once and read back on a repeated call; a problem resolved already, as `launch` gets
        one from a library call, resolves to itself."""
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


def _bit_exact(guarantee: Reproducibility) -> bool:
    """Whether a launch promises its bits: REPEATABLE and PORTABLE do, NATIVE does not."""
    return guarantee.rank >= Reproducibility.REPEATABLE.rank


@cache
def _dispatcher(key: str, target: Target) -> Dispatcher:
    """The dispatcher of `target` under the settings of `key`, built once."""
    snapshot = _snapshots[key]
    listed = _listed(target)
    found: dict[Op, list[Candidate]] = {op: [candidate for candidate in listed if candidate.op == op] for op in Op}
    mode = Mode(snapshot.dispatch.mode)
    per_op = {op: Mode(value) for op in Op if (value := getattr(snapshot.dispatch, op.value)) is not None}
    adapter = next((each.adapter for each in System().devices if each.adapter.target == target), None)
    return Dispatcher(target, found, mode, per_op, adapter, scope=NumericContract.of(snapshot.numerics))


def _listed(target: Target) -> list[Candidate]:
    """The candidates of `target`: krn's own and its vendor's.

    Each says in `unavailable` if its library is missing on this machine."""
    listed: list[Candidate] = [*OURS]
    if "cublaslt" in target.libraries:
        listed += cublaslt.CANDIDATES
    if "cusparse" in target.libraries:
        listed += cusparse.CANDIDATES
    return listed


def dispatcher(target: Target) -> Dispatcher:
    """The dispatch for a call on `target`, the device the call runs on, not the machine's default."""
    snapshot = current_settings()
    _snapshots[snapshot.key] = snapshot
    return _dispatcher(snapshot.key, target)


def forget() -> None:
    """Drop every dispatcher built, so the next call builds one from the settings as they are then."""
    _dispatcher.cache_clear()
