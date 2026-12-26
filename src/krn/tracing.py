"""Observe host dispatch without synchronizing devices or retaining input tensors."""

import sys
import traceback
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from functools import partial, wraps
from inspect import getattr_static, isasyncgenfunction, iscoroutinefunction, isgeneratorfunction, ismethod, unwrap
from itertools import islice
from math import isfinite
from pathlib import Path
from time import perf_counter_ns
from types import CodeType, FrameType, FunctionType, MethodType, TracebackType
from typing import TYPE_CHECKING, Concatenate, Literal
from weakref import ReferenceType, ref

from ._internals.dataclass import value
from .errors import Span
from .invocation import Invocation, identities, invocation_key
from .structure import Decision

if TYPE_CHECKING:
    from .compiler.choice import CompilerChoice
    from .compiler.timing import BuildTime
    from .debug import Recorder, SourceMap, _History

__all__ = [
    "Branch",
    "BranchCheck",
    "Execution",
    "Invocation",
    "Trace",
    "TraceEvent",
    "Verification",
    "Watch",
    "trace",
]

type Kind = Literal[
    "selection",
    "candidate",
    "dispatch",
    "plan",
    "launch",
    "replay",
    "bound",
    "capture",
    "specialization",
    "verification",
    "branch",
]
type Binding = Literal["direct", "prefix", "template", "workspace"]
type Outcome = Literal["returned", "declined", "failed"]


type PathLabels = tuple[tuple[str, int], ...]

PACKAGE = f"{Path(__file__).resolve().parent}/"


@value
class _Site:
    """Detached Python source range. Never retain the receiver or its frame."""

    span: Span
    name: str
    end_line: int | None
    column: int | None
    end_column: int | None

    @classmethod
    def capture(cls, frame: FrameType) -> _Site:
        code = frame.f_code
        offset = max(frame.f_lasti // 2, 0)
        start, end, col, stop = next(islice(code.co_positions(), offset, None), (None, None, None, None))
        span = Span(code.co_filename, start or frame.f_lineno, (col or 0) + 1)
        return cls(span=span, name=code.co_name, end_line=end, column=col, end_column=stop)

    def summary(self) -> traceback.FrameSummary:
        return traceback.FrameSummary(
            self.span.file,
            self.span.line,
            self.name,
            lookup_line=False,
            end_lineno=self.end_line,
            colno=self.column,
            end_colno=self.end_column,
        )


def _check_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= sys.maxsize:
        raise ValueError("expected a nonnegative stack limit up to sys.maxsize")


def _callers(scope: Trace, limit: int) -> tuple[_Site, ...]:
    """Capture the nearest external frames first."""
    sites = []
    frame = sys._getframe(1)
    while frame is not None and len(sites) < limit:
        if not frame.f_code.co_filename.startswith(PACKAGE) and frame.f_globals.get("__name__") != "contextlib":
            if limit == 1:
                previous = scope._caller
                if previous and previous[0]() is frame.f_code and previous[1] == frame.f_lasti:
                    return previous[2]
                nearest = (_Site.capture(frame),)
                scope._caller = ref(frame.f_code), frame.f_lasti, nearest
                return nearest
            sites.append(_Site.capture(frame))
        frame = frame.f_back
    return tuple(sites)


@value
class Verification:
    """Maximum absolute error before and after refinement in a checked call."""

    reference: str
    limit: float
    initial: float
    final: float

    @property
    def passed(self) -> bool:
        return isfinite(self.final) and self.final <= self.limit


@value
class BranchCheck:
    """A conditional predicate in group order. Zero means skipped, one passed, two failed."""

    name: str
    on_fallback: bool
    outcomes: bytes

    @property
    def tested(self) -> int:
        return len(self.outcomes) - self.outcomes.count(0)

    @property
    def passed(self) -> int:
        return self.outcomes.count(1)


@value
class Branch:
    """One fallback bit per group in linear block order, then local group order."""

    fallback: str
    groups_per_block: int
    flags: bytes
    checks: tuple[BranchCheck, ...] = ()

    @property
    def blocks(self) -> int:
        return len(self.flags) // self.groups_per_block

    @property
    def fallbacks(self) -> int:
        return self.flags.count(1)


@value
class TraceEvent:
    """One completed host operation. Host time includes nested calls."""

    kind: Kind
    name: str
    target: str
    host_ns: int
    route: str | None = None
    outcome: Outcome = "returned"
    reason: str | None = None
    decision: Decision | None = None
    verification: Verification | None = None
    branch: Branch | None = None
    invocation: Invocation | None = None
    site: Span | None = None
    _sites: tuple[_Site, ...] = field(default=(), repr=False, compare=False)
    source_map: SourceMap | None = None
    build_id: str | None = None
    path: PathLabels = ()
    compiler_choices: tuple[CompilerChoice, ...] = ()
    build_times: tuple[BuildTime, ...] = ()
    binding: Binding | None = None
    rebound: tuple[int, ...] | None = None

    @property
    def callers(self) -> tuple[Span, ...]:
        """Return captured positions with the direct caller first."""
        if self._sites:
            return tuple(site.span for site in self._sites)
        return () if self.site is None else (self.site,)

    @property
    def stack(self) -> traceback.StackSummary:
        """Return a fresh Python stack in traceback order, without locals."""
        return traceback.StackSummary.from_list([site.summary() for site in reversed(self._sites)])

    @property
    def schedule_id(self) -> str | None:
        """Hash the decision only when a consumer needs its persistent identity."""
        return self.invocation.schedule_id if self.invocation is not None else None

    @property
    def invocation_id(self) -> int | None:
        return self.invocation.id if self.invocation is not None else None

    def limit_stack(self, limit: int) -> TraceEvent:
        """Keep only the nearest Python callers. Zero removes the host site."""
        _check_limit(limit)
        if limit == 0 and self.site is not None:
            return replace(self, site=None, _sites=())
        return replace(self, _sites=self._sites[:limit]) if limit < len(self._sites) else self

    def in_call(self, label: str) -> bool:
        """Match any enclosing named invocation."""
        return any(name == label for name, _ in self.path)


@value
class Watch:
    """Match a host event by scope and dispatch facts."""

    call: str | None = None
    name: str | None = None
    kind: Kind | None = None
    outcome: Outcome | None = None
    operation: str | None = None
    schedule_id: str | None = None
    target: str | None = None
    route: str | None = None
    predicate: Callable[[TraceEvent], bool] | None = None
    invocation_id: int | None = None
    binding: Binding | None = None
    rebound: tuple[int, ...] | None = None

    @staticmethod
    def _caller_code(function: Callable) -> CodeType:
        """Resolve the Python body without binding a layer's call descriptor."""
        body = unwrap(function)
        seen: list[partial] = []
        while isinstance(body, partial):
            if any(body is previous for previous in seen):
                raise ValueError("cycle in partial wrappers")
            seen.append(body)
            body = unwrap(body.func)
        if not isinstance(body, FunctionType | MethodType):
            body = unwrap(getattr_static(type(body), "__call__", None))
        code = getattr(body, "__code__", None)
        if not isinstance(code, CodeType):
            raise TypeError("Watch.caller expects a callable with a Python body and source positions")
        return code

    @classmethod
    def caller(cls, function: Callable, *, nested: bool = False) -> Watch:
        """Match the nearest Python caller or any captured caller with nested=True."""
        code = cls._caller_code(function)
        sites = frozenset(
            Span(code.co_filename, line, (column or 0) + 1)
            for line, _, column, _ in code.co_positions()
            if line is not None
        )
        if not nested:
            return cls(predicate=lambda event: event.site in sites)
        return cls(predicate=lambda event: any(site in sites for site in event.callers))

    @classmethod
    def within(cls, label: str, *nested: str) -> Watch:
        """Match adjacent call labels anywhere in the stack, including their descendants."""
        labels = (label, *nested)

        def matches(event: TraceEvent) -> bool:
            names = tuple(name for name, _ in event.path)
            return any(names[i : i + len(labels)] == labels for i in range(len(names) - len(labels) + 1))

        return cls(predicate=matches)

    @classmethod
    def under(cls, operation: str | Callable[[Decision], bool]) -> Watch:
        """Match events owned by this decision or any nested schedule."""

        def matches(event: TraceEvent) -> bool:
            if event.invocation is None:
                return False
            return any(
                owner.decision.operation == operation if isinstance(operation, str) else operation(owner.decision)
                for owner in event.invocation.lineage()
            )

        return cls(predicate=matches)

    @classmethod
    def compiler(cls, pass_name: str, *, value: str | None = None) -> Watch:
        """Match a specialization by compiler pass and optional exact value."""

        def matches(event: TraceEvent) -> bool:
            return any(
                choice.pass_name == pass_name and (value is None or choice.value == value)
                for choice in event.compiler_choices
            )

        return cls(predicate=matches)

    @classmethod
    def slower_than(cls, host_ns: int, *, stage: str | None = None) -> Watch:
        """Match a host event or any single attempt at a named build stage."""
        if host_ns < 0:
            raise ValueError("expected a nonnegative host duration in nanoseconds")
        if stage is None:
            return cls(predicate=lambda event: event.host_ns > host_ns)
        return cls(
            predicate=lambda event: any(item.stage == stage and item.host_ns > host_ns for item in event.build_times)
        )

    @classmethod
    def parameter(cls, name: str, expected: str | int) -> Watch:
        """Match decisions declaring this parameter and value."""
        return cls(predicate=lambda event: event.decision is not None and (name, expected) in event.decision.parameters)

    def __and__(self, other: Callable[[TraceEvent], bool]) -> Watch:
        return Watch(predicate=lambda event: self(event) and other(event))

    def __or__(self, other: Callable[[TraceEvent], bool]) -> Watch:
        return Watch(predicate=lambda event: self(event) or other(event))

    def __invert__(self) -> Watch:
        return Watch(predicate=lambda event: not self(event))

    def _matches(self, event: TraceEvent) -> bool:
        return (
            (self.call is None or event.in_call(self.call))
            and (self.schedule_id is None or event.schedule_id == self.schedule_id)
            and (self.invocation_id is None or event.invocation_id == self.invocation_id)
            and (self.name is None or self.name == event.name)
            and (self.target is None or self.target == event.target)
            and (self.binding is None or self.binding == event.binding)
            and (self.rebound is None or self.rebound == event.rebound)
            and (self.route is None or self.route == event.route)
            and (self.kind is None or self.kind == event.kind)
            and (self.outcome is None or self.outcome == event.outcome)
        )

    def __call__(self, event: TraceEvent) -> bool:
        if not self._matches(event) or (self.predicate is not None and not self.predicate(event)):
            return False
        return self.operation is None or (event.decision is not None and event.decision.operation == self.operation)


@value
class Execution:
    """One scheduled call, its directly owned events and nested calls."""

    invocation: Invocation
    events: tuple[TraceEvent, ...]
    children: tuple[Execution, ...]

    def __repr__(self) -> str:
        return (
            f"Execution(operation={self.decision.operation}, implementation={self.decision.implementation!r}, "
            f"id={self.invocation.id}, events={len(self.events)}, children={len(self.children)})"
        )

    @property
    def decision(self) -> Decision:
        return self.invocation.decision


@dataclass(slots=True)
class Trace:
    """Events in completion order for one scope."""

    events: list[TraceEvent] | _History[TraceEvent] = field(default_factory=list, init=False)
    recorder: Recorder | None = field(default=None, kw_only=True, repr=False, compare=False)
    on_event: Callable[[TraceEvent], None] | None = None
    break_when: Callable[[TraceEvent], bool] | None = None
    where: Callable[[TraceEvent], bool] | None = None
    path: PathLabels = field(default=(), kw_only=True)
    specializations: bool = field(default=False, kw_only=True)
    branches: bool = field(default=False, kw_only=True)
    retain: bool = field(default=True, kw_only=True)
    label: str | None = field(default=None, kw_only=True)
    stack_limit: int = field(default=1, kw_only=True)
    _caller: tuple[ReferenceType[CodeType], int, tuple[_Site]] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _closed: bool = field(default=False, init=False)
    _token: Token[tuple[Trace, ...]] | None = field(default=None, init=False, repr=False, compare=False)

    @staticmethod
    def current() -> Trace | None:
        """Inspect the innermost live scope from a Python breakpoint."""
        for scope in reversed(active()):
            if not scope.closed:
                return scope
        hook = _inspecting.get()
        return hook[0] if hook is not None and not hook[0].closed else None

    @property
    def last(self) -> TraceEvent | None:
        """Inspect the event at a breakpoint, otherwise read the retained history."""
        hook = _inspecting.get()
        if hook is not None and hook[0] is self and not self.closed:
            return hook[1]
        return self.events[-1] if self.events else None

    def __post_init__(self) -> None:
        _check_limit(self.stack_limit)
        if self.recorder is not None:
            self.events = self.recorder._events
        if self.label is not None and not isinstance(self.label, str):
            raise TypeError("trace label must be a string")

    def __enter__(self) -> Trace:
        """Open a one-shot scope with this trace's filters."""
        if self.closed or self._token is not None:
            raise RuntimeError("Cannot reopen a trace. Create a new krn.Trace().")
        self.path = current_path()
        if self.label is not None:
            self.path = (*self.path, (self.label, next(identities)))
        self._token = _active.set((*_open_scopes(), self))
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        assert self._token is not None
        _active.reset(self._token)
        self._token = None
        self._caller = None
        self._closed = True

    @staticmethod
    def method[T](label: Callable[[T], str]):
        """Name an instance method by its receiver while an outer trace is open."""

        def decorate[**P, R](method: Callable[Concatenate[T, P], R]) -> Callable[Concatenate[T, P], R]:
            body = unwrap(method)
            if iscoroutinefunction(body) or isgeneratorfunction(body) or isasyncgenfunction(body):
                raise TypeError("Trace.method requires a synchronous method without yield")

            @wraps(method)
            def named(receiver: T, /, *args: P.args, **kwargs: P.kwargs) -> R:
                if not active() or not _open_scopes():
                    return method(receiver, *args, **kwargs)
                name = label(receiver)
                if not isinstance(name, str) or not name:
                    raise ValueError("expected a nonempty trace label")
                with trace(name) as call:
                    call.retain = False
                    return method(receiver, *args, **kwargs)

            return named

        return decorate

    @property
    def closed(self) -> bool:
        """Whether the scope has finished receiving events."""
        return self._closed

    def _snapshot(self, path: PathLabels, events: list[TraceEvent]) -> Trace:
        scope = type(self)(path=path, stack_limit=self.stack_limit)
        scope.events = events
        scope._closed = True
        return scope

    def select(self, where: Callable[[TraceEvent], bool]) -> Trace:
        """Apply a trace predicate to retained events without running the work again."""
        return self._snapshot(self.path, [event for event in self.events if where(event)])

    def invocations(self, operation: str | None = None) -> tuple[Invocation, ...]:
        """Scheduled executions in entry order, even when only their child events were retained."""
        found = {
            item.id: item
            for event in self.events
            if (item := event.invocation) is not None and (operation is None or item.decision.operation == operation)
        }
        return tuple(found[key] for key in sorted(found))

    def executions(self, *, nested: bool = False) -> tuple[Execution, ...]:
        """Return root schedules or every node in entry order, retaining ancestors of filtered events."""
        owners: dict[int, Invocation] = {}
        events: dict[int, list[TraceEvent]] = {}
        for event in self.events:
            if event.invocation is None:
                continue
            events.setdefault(event.invocation.id, []).append(event)
            for owner in event.invocation.lineage():
                if owner.id in owners:
                    break
                owners[owner.id] = owner
        ordered: list[Execution] = []
        children: dict[int, list[Execution]] = {}
        for key in sorted(owners, reverse=True):
            owner = owners[key]
            node = Execution(
                invocation=owner, events=tuple(events.get(key, ())), children=tuple(reversed(children.pop(key, [])))
            )
            parent = owner.parent.id if owner.parent else None
            if parent is not None:
                children.setdefault(parent, []).append(node)
            if nested or parent is None:
                ordered.append(node)
        return tuple(reversed(ordered))

    def for_invocation(self, invocation: Invocation | int, *, nested: bool = True) -> Trace:
        """Keep this execution and optionally its nested schedules."""
        key = invocation_key(invocation)
        if not nested:
            return self.select(Watch(invocation_id=key))
        return self.select(lambda event: event.invocation is not None and key in event.invocation.path)

    def children(self) -> tuple[Trace, ...]:
        """Direct named calls in entry order, each including its descendants."""
        depth = len(self.path)
        groups: dict[PathLabels, list[TraceEvent]] = {}
        for event in self.events:
            if len(event.path) > depth:
                groups.setdefault(event.path[: depth + 1], []).append(event)
        return self._calls(groups)

    def calls(self, label: str) -> tuple[Trace, ...]:
        """Group retained events by named invocation, including nested work."""
        groups: dict[PathLabels, list[TraceEvent]] = {}
        for event in self.events:
            for depth, (name, _) in enumerate(event.path):
                if name == label:
                    groups.setdefault(event.path[: depth + 1], []).append(event)
        return self._calls(groups)

    def _calls(self, groups: Mapping[PathLabels, list[TraceEvent]]) -> tuple[Trace, ...]:
        paths = sorted(groups, key=lambda path: path[-1][1])
        return tuple(self._snapshot(path, groups[path]) for path in paths)

    def decisions(self, operation: str | None = None, *, kind: Kind | None = None) -> tuple[Decision, ...]:
        """Return matching decisions in completion order, including repeated choices."""
        return tuple(
            event.decision
            for event in self.events
            if event.decision is not None
            and (operation is None or event.decision.operation == operation)
            and (kind is None or event.kind == kind)
        )

    def decision(self, operation: str | None = None, *, kind: Kind | None = None) -> Decision:
        """Require exactly one matching decision, so repeated calls cannot hide a change."""
        matches = self.decisions(operation, kind=kind)
        if len(matches) != 1:
            raise LookupError(
                f"Expected one decision for operation={operation!r}, kind={kind!r}, found {len(matches)}. "
                "Use decisions() to inspect the sequence."
            )
        return matches[0]

    def runfunc[**P, R](self, func: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Call a synchronous function and accumulate its events, returning its result."""
        if self.closed:
            raise RuntimeError("Cannot record into a closed trace. Create a new krn.Trace().")
        for scope in _open_scopes():
            if scope is self or (ismethod(scope.on_event) and scope.on_event == self.receive):
                return func(*args, **kwargs)
        with Trace(
            label=self.label,
            on_event=self.receive,
            specializations=self.specializations,
            stack_limit=self.stack_limit,
            retain=False,
        ):
            return func(*args, **kwargs)

    def receive(self, event: TraceEvent) -> None:
        """Inspect a completed event with an ordinary Python debugger or callback."""
        if self.closed or (self.where is not None and not self.where(event)):
            return
        if self.retain:
            self.events.append(event)
        if self.on_event is not None or self.break_when is not None:
            with _inspecting.set((self, event)):
                if self.on_event is not None:
                    self.on_event(event)
                if self.break_when is not None and self.break_when(event):
                    breakpoint()


_inspecting: ContextVar[tuple[Trace, TraceEvent] | None] = ContextVar("krn_inspecting", default=None)
_active: ContextVar[tuple[Trace, ...]] = ContextVar("krn_trace", default=())
active = _active.get


def _open_scopes() -> tuple[Trace, ...]:
    """A copied context may outlive the with block that created it."""
    scopes = active()
    if not scopes or (len(scopes) == 1 and not scopes[0].closed):
        return scopes
    return tuple(scope for scope in scopes if not scope.closed)


def observing_branches() -> bool:
    """Only instrument fresh calls inside a live diagnostic scope."""
    return any(scope.branches and not scope.closed for scope in active())


def specialization_start() -> tuple[int | None, list[BuildTime] | None]:
    """Time plan resolution only under an opt-in trace."""
    for scope in active():
        if scope.specializations and not scope.closed:
            return perf_counter_ns(), []
    return None, None


def current_path() -> PathLabels:
    """The innermost live host invocation, including its parents."""
    for scope in reversed(active()):
        if not scope.closed:
            return scope.path
    return ()


@contextmanager
def trace(
    label: str | None = None,
    *,
    specializations: bool = False,
    branches: bool = False,
    limit: int | None = None,
    retain: bool = True,
    stack_limit: int = 1,
    where: Callable[[TraceEvent], bool] | None = None,
    on_event: Callable[[TraceEvent], None] | None = None,
    break_when: Callable[[TraceEvent], bool] | None = None,
) -> Generator[Trace]:
    """Collect events in a with block or decorate a synchronous host function.

    branches=True instruments supported guards and reads the results synchronously.
    Use a separate run for timing.
    """
    recorder = None
    if limit is not None:
        if not retain:
            raise ValueError("a trace limit requires retention")
        from .debug import Recorder

        recorder = Recorder(label or "trace", limit=limit)
    with Trace(
        label=label,
        recorder=recorder,
        retain=retain,
        stack_limit=stack_limit,
        specializations=specializations,
        branches=branches,
        where=where,
        on_event=on_event,
        break_when=break_when,
    ) as scope:
        yield scope


_current: ContextVar[Invocation | None] = ContextVar("krn_invocation", default=None)


def current_invocation() -> Invocation | None:
    """A copied context cannot attribute work to a finished trace."""
    return _current.get() if _open_scopes() else None


@contextmanager
def scheduled(choice: Decision | Invocation | None) -> Generator[None]:
    """Keep one execution identity through selection, attempts and launches."""
    if choice is None or not active():
        yield
        return
    if isinstance(choice, Decision):
        choice = Invocation(decision=choice, parent=current_invocation())
    token = _current.set(choice)
    try:
        yield
    finally:
        _current.reset(token)


def finish(
    start: int,
    kind: Kind,
    name: str,
    target: str,
    route: str | None = None,
    outcome: Outcome = "returned",
    reason: str | None = None,
    decision: Decision | None = None,
    *,
    source_map: SourceMap | None = None,
    build_id: str | None = None,
    compiler_choices: tuple[CompilerChoice, ...] = (),
    build_times: tuple[BuildTime, ...] = (),
    replay: Replay | None = None,
    verification: Verification | None = None,
    branch: Branch | None = None,
) -> None:
    """Suppress observation of the callbacks themselves."""
    elapsed = perf_counter_ns() - start
    scopes = _open_scopes()
    path = scopes[-1].path if scopes else ()
    if branch is not None:
        scopes = tuple(scope for scope in scopes if scope.branches)
    if not scopes:
        return
    invocation = _current.get()
    depth = scopes[0].stack_limit if len(scopes) == 1 else max(scope.stack_limit for scope in scopes)
    sites = _callers(scopes[0], depth) if depth else ()
    event = TraceEvent(
        kind=kind,
        name=name,
        target=target,
        host_ns=elapsed,
        route=route,
        outcome=outcome,
        reason=reason,
        decision=decision,
        verification=verification,
        branch=branch,
        invocation=invocation,
        site=sites[0].span if sites else None,
        _sites=sites,
        source_map=source_map,
        build_id=build_id,
        compiler_choices=compiler_choices,
        build_times=build_times,
        binding=replay.binding if replay else None,
        rebound=replay.rebound if replay else None,
        path=path,
    )
    if len(scopes) == 1:
        scope = scopes[0]
        if type(scope) is Trace and scope.on_event is scope.break_when is scope.where is None:
            if scope.retain and (kind != "specialization" or scope.specializations):
                scope.events.append(event)
            return
    token_invocation = _current.set(None)
    token = _active.set(())
    try:
        for scope in scopes:
            if kind != "specialization" or scope.specializations:
                scope.receive(event.limit_stack(scope.stack_limit))
    finally:
        _active.reset(token)
        _current.reset(token_invocation)


@value
class Replay:
    """How a held launch binds the current inputs."""

    binding: Binding
    rebound: tuple[int, ...] = ()


@contextmanager
def observe(
    kind: Kind,
    name: str,
    target: str,
    route: str | Replay | None = None,
    refusals: tuple[type[Exception], ...] = (),
) -> Generator[None]:
    replay = None
    if isinstance(route, Replay):
        replay, route = route, "held"
    start = perf_counter_ns()
    try:
        yield
    except Exception as error:
        outcome = "declined" if isinstance(error, refusals) else "failed"
        finish(start, kind, name, target, route, outcome, str(error), replay=replay)
        raise
    else:
        finish(start, kind, name, target, route, replay=replay)
