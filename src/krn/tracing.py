"""What krn does on the host: each selection, launch and replay of a `with krn.trace()` block, in the order they end.

Tracing never waits for a device and never holds a tensor."""

import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter_ns
from typing import Literal

from ._internals.dataclass import value
from .errors import Span
from .structure import Decision

type Kind = Literal["selection", "candidate", "dispatch", "plan", "launch", "replay", "capture", "verification"]
type Binding = Literal["direct", "prefix", "template", "workspace"]
type Outcome = Literal["returned", "declined", "failed"]

PACKAGE = f"{Path(__file__).resolve().parent}/"


@value
class Replay:
    """How a held call binds its inputs to a launch: the way, and the places of the inputs that are new ones."""

    binding: Binding
    rebound: tuple[int, ...] = ()


@value
class TraceEvent:
    """One operation of the host that ended.

    host_ns: its time on the host, that of the events inside it included.
    route: the way it took, such as the candidate that ran or how a launch was kept.
    decision: what a selection chose.
    owner: the decision that the event carries out.
    site: the line outside krn that led to it."""

    kind: Kind
    name: str
    target: str
    host_ns: int
    route: str | None = None
    outcome: Outcome = "returned"
    reason: str | None = None
    decision: Decision | None = None
    owner: Decision | None = None
    site: Span | None = None
    binding: Binding | None = None
    rebound: tuple[int, ...] | None = None

    @property
    def schedule_id(self) -> str | None:
        """The digest of the decision that the event carries out."""
        return self.owner.schedule_id if self.owner is not None else None


class Trace:
    """The events of one `with krn.trace()` block."""

    def __init__(self, on_event: Callable[[TraceEvent], None] | None = None) -> None:
        self.events: list[TraceEvent] = []
        self.on_event = on_event

    def decisions(self, operation: str | None = None, *, kind: Kind | None = None) -> tuple[Decision, ...]:
        """The decisions of an operation or of a kind of event, repeats included."""
        return tuple(
            event.decision
            for event in self.events
            if event.decision is not None
            and operation in (None, event.decision.operation)
            and kind in (None, event.kind)
        )

    def decision(self, operation: str | None = None, *, kind: Kind | None = None) -> Decision:
        """The only decision that matches, so that a repeated call cannot hide a change."""
        found = self.decisions(operation, kind=kind)
        if len(found) != 1:
            raise LookupError(f"the trace holds {len(found)} decisions of {operation=} and {kind=}: read `decisions()`")
        return found[0]

    def receive(self, event: TraceEvent) -> None:
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)


_active: ContextVar[tuple[Trace, ...]] = ContextVar("krn_trace", default=())
_owner: ContextVar[Decision | None] = ContextVar("krn_trace_owner", default=None)
active = _active.get


@contextmanager
def trace(*, on_event: Callable[[TraceEvent], None] | None = None) -> Generator[Trace]:
    """Collect what krn does on the host while the block runs. Nested blocks each collect their own.

    on_event: called with each event as it ends, where `breakpoint()` stops with the caller's frames in reach."""
    scope = Trace(on_event)
    token = _active.set((*active(), scope))
    try:
        yield scope
    finally:
        _active.reset(token)


@contextmanager
def scheduled(decision: Decision | None) -> Generator[None]:
    """Make `decision` the owner of the events of the block."""
    token = _owner.set(decision)
    try:
        yield
    finally:
        _owner.reset(token)


def _caller() -> Span | None:
    """The nearest line outside krn that led here."""
    frame = sys._getframe(2)
    while frame is not None and (
        frame.f_code.co_filename.startswith(PACKAGE) or frame.f_globals.get("__name__") == "contextlib"
    ):
        frame = frame.f_back
    return None if frame is None else Span(frame.f_code.co_filename, frame.f_lineno, 1)


def finish(
    start: int,
    kind: Kind,
    name: str,
    target: str,
    route: str | Replay | None = None,
    outcome: Outcome = "returned",
    reason: str | None = None,
    decision: Decision | None = None,
) -> None:
    """Give the open traces the event that began at `start`, and trace nothing that their callbacks do."""
    elapsed, scopes = perf_counter_ns() - start, active()
    if not scopes:
        return
    replay = route if isinstance(route, Replay) else None
    event = TraceEvent(
        kind=kind,
        name=name,
        target=target,
        host_ns=elapsed,
        route="held" if isinstance(route, Replay) else route,
        outcome=outcome,
        reason=reason,
        decision=decision,
        owner=_owner.get(),
        site=_caller(),
        binding=replay.binding if replay else None,
        rebound=replay.rebound if replay else None,
    )
    token = _active.set(())
    try:
        for scope in scopes:
            scope.receive(event)
    finally:
        _active.reset(token)


@contextmanager
def observe(
    kind: Kind,
    name: str,
    target: str,
    route: str | Replay | None = None,
    refusals: tuple[type[Exception], ...] = (),
) -> Generator[None]:
    """Time the block as one event. An error of `refusals` is a route that declined, any other a failure."""
    start = perf_counter_ns()
    try:
        yield
    except Exception as error:
        finish(start, kind, name, target, route, "declined" if isinstance(error, refusals) else "failed", str(error))
        raise
    finish(start, kind, name, target, route)
