import logging
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field, is_dataclass
from functools import partial
from time import perf_counter
from types import UnionType

from .._internals.budget import BoundedMap
from ..errors import CaptureError
from ..facts.targets import Condition, Level, Vendor
from ..frontend.tensor import Tensor
from ..runtime.api import Device, current_stream, place
from ..runtime.settings import current_settings
from .candidates import Declined

log = logging.getLogger(__name__)
REFUSALS = (Declined, CaptureError, NotImplementedError)
BATCH = 0.005  # seconds of calls one timing batch holds, so that the wait at its end is a small part of it
SHORT = 0.001  # seconds a run with its wait may take for the body to count as short: it is timed in LONG calls
LONG = (
    256  # the calls of a short body's batch, several of what a device commits together (Apple's command batch holds 64)
)
ROUNDS = 6  # the batches a body is timed over, at most
WARM = 48  # the calls made before the timing, which a library's first calls do not count in
SETTLED = 0.97  # a batch not this much faster than the best counts as settled
BUDGET = 0.08  # seconds past which a body is timed no further: a large product's one run is its measure
TIE = 1.05  # a body that comes earlier in the order of the bodies wins over a later one that is not this much faster


def size_classes[**P](*values: P.args, **named: P.kwargs) -> Hashable:
    """A call as the choice of its body reads it: each tensor's element type and the size class of each extent, every
    other argument as it is."""
    return tuple(
        (value.dtype, tuple(extent.bit_length() for extent in value.shape)) if isinstance(value, Tensor) else value
        for value in (*values, *named.values())
    )


def _fastest[R](run: Callable[[], R], wait: Callable[[], None]) -> float:
    """The seconds a call of `run` takes in steady state. A first run, which compiles what the body compiles, is not
    counted; a second one with the device waited for sizes a batch of calls that lasts `BATCH`. A library's first calls
    are slow (MPSGraph's take 40 calls to settle), so `WARM` calls are made next unless they would take longer than
    `BUDGET`. Then rounds are timed until two in a row are no faster than the best. A round of a body shorter than a
    batch times a batch and one four times as long, and takes the difference over the extra calls, which leaves out the
    wait that ends each (a quarter of a millisecond, as long as a small product); a longer body is timed on one call."""

    def timed(calls: int) -> float:
        start = perf_counter()
        for _ in range(calls):
            run()
        wait()
        return perf_counter() - start

    run()
    wait()
    first = timed(1)
    calls = LONG if first < SHORT else max(1, min(LONG, int(BATCH / first)))
    for _ in range(min(-(-WARM // calls), int(BUDGET / (calls * first)))):
        timed(calls)
    best, spent, settled = float("inf"), 0.0, 0
    for _ in range(ROUNDS):
        if calls == 1:
            seconds = timed(1)
        else:
            short, long = timed(calls), timed(4 * calls)
            seconds = (long - short) / (3 * calls) if long > short else long / (4 * calls)
        settled = settled + 1 if seconds >= best * SETTLED else 0
        best, spent = min(best, seconds), spent + seconds * 5 * calls
        if settled >= 2 or spent > BUDGET:
            break
    return best


@dataclass(slots=True, eq=False)
class General[**P, R]:
    """A host function of device tensors with one body a class of device, as a kernel's `.on` has for its code. The
    decorated function is the portable body, krn's own kernels. `@name.on(condition)` adds a body for the devices its
    condition holds on, which calls a vendor library (`krn.lang.<vendor>.<library>`) and raises `Declined` for the
    arguments the library does not take. A call runs the fastest body that takes its arguments: the first call of a
    problem runs each body once to make its plans, times one more run of each with the device waited for, and keeps
    the fastest for the later calls of the problem. The portable body's refusal is the call's when no body takes it.

    Every body has a label (`on(condition, label=...)`, the function's name by default; `own` for the portable one). A
    `pin` that names a label limits the call to that body, `"vendor"` to the bodies of the devices, and any other name
    leaves the call to the portable body, which refuses what it does not know. A call under graph capture runs the
    portable body, since nothing is timed or run twice while a graph records."""

    portable: Callable[P, R]
    key: Callable[P, Hashable] | None = None
    pin: Callable[[], str | None] | None = None
    own: str = "ours"
    prepare: Callable[P, Callable[[], R]] | None = None
    nodes: list[tuple[Condition, Callable[P, R]]] = field(default_factory=list)
    labels: dict[Callable[P, R], str] = field(default_factory=dict)
    plans: dict[Callable[P, R], Callable[P, Callable[[], R]]] = field(default_factory=dict)
    chosen: BoundedMap[Hashable, Callable[P, R]] = field(default_factory=BoundedMap)
    planned: BoundedMap[Hashable, Callable[P, R]] = field(default_factory=BoundedMap)

    def on(
        self,
        condition: Level | Condition | UnionType | Vendor,
        label: str | None = None,
        prepare: Callable[P, Callable[[], R]] | None = None,
    ) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """A body for the devices `condition` holds on, with the portable body's parameters."""
        key = Condition.of(condition)

        def register(body: Callable[P, R]) -> Callable[P, R]:
            self.nodes.append((key, body))
            self.labels[body] = label or _named(body).rpartition(".")[2]
            if prepare is not None:
                self.plans[body] = prepare
            return body

        return register

    def _site(self, *args: P.args, **kwargs: P.kwargs) -> tuple[Device, tuple[str, Hashable, str | None]]:
        """The device the call's tensors live on, a struct of tensors counted as for a launch, and the problem the
        call is there."""
        device = place(
            value
            for value in (*args, *kwargs.values())
            if isinstance(value, Tensor) or (is_dataclass(value) and not isinstance(value, type))
        )
        pinned = self.pin() if self.pin is not None else None
        return device, (device.target.arch, (self.key or size_classes)(*args, **kwargs), pinned)

    def _bodies(self, device: Device, pinned: str | None) -> list[Callable[P, R]]:
        """The bodies that may take a call on `device`, the portable one last, as the pin limits them."""
        bodies = [body for condition, body in self.nodes if condition.matches(device.target)]
        if pinned == "vendor":
            return bodies or [self.portable]
        if pinned is not None:
            named = [body for body in bodies if self.labels[body] == pinned]
            return named or [self.portable]
        return [*bodies, self.portable]

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        device, problem = self._site(*args, **kwargs)
        if (current_stream.get() or device.default_stream).capturing:
            return self.portable(*args, **kwargs)
        if (kept := self.chosen.get(problem)) is not None:
            try:
                return kept(*args, **kwargs)
            except Declined as declined:  # the layout of this call's operands only: the next body that takes them
                log.info("%s: %s declines this call: %s", self.name, _named(kept), declined)
                others = [body for body in self._bodies(device, problem[2]) if body is not kept]
                if not others:
                    raise
                return next(iter(self._taking(others, args, kwargs, first=True).values()))
        bodies = self._bodies(device, problem[2])
        results = self._taking(bodies, args, kwargs)

        def run(body: Callable[P, R]) -> None:
            results[body] = body(*args, **kwargs)

        seconds = {body: _fastest(partial(run, body), device.sync) for body in results} if len(results) > 1 else {}
        fastest = self._first_within(seconds) if seconds else next(iter(results))
        preferred = self.chosen.setdefault(problem, fastest)
        selected = preferred if preferred in results else fastest
        log.info(
            "%s: %s takes %s of %s", self.name, problem[0], _named(selected), {_named(b): s for b, s in seconds.items()}
        )
        if selected is not next(reversed(results)):
            return selected(*args, **kwargs)
        return results[selected]

    def _taking(
        self, bodies: Sequence[Callable[P, R]], args: tuple, kwargs: dict, *, first: bool = False
    ) -> dict[Callable[P, R], R]:
        """Run each of `bodies` once, only up to the first that takes the call when `first`, and return the result of
        each that took it. With none, the refusal of the last body, the portable one, is raised."""
        results: dict[Callable[P, R], R] = {}
        refusal: Exception | None = None
        for body in bodies:
            try:
                results[body] = body(*args, **kwargs)
            except REFUSALS as refused:
                log.info("%s: %s leaves the call: %s", self.name, _named(body), refused)
                refusal = refused
                continue
            if first:
                break
        if not results and refusal is not None:
            raise refusal
        return results

    def plan(self, *args: P.args, **kwargs: P.kwargs) -> Callable[[], R]:
        """The call of these arguments made once and kept: what it returns runs the fastest body on these arguments
        again with nothing else done. A body registered with a `prepare` function of its parameters
        (`on(..., prepare=...)`, the General's own `prepare` for the portable body) gets it called, which returns what
        to run: the objects the body builds on every call (a library's kernel, a descriptor, a graph) made once. The
        first plan of a problem times each body's prepared run, not its call, since a plan has no per-call work to
        count, and keeps the fastest for the plans of the problem; the plan has run once when it is made. The tensors
        are the call's, so the plan reads and writes them as they are when it runs."""
        return self.plan_with_label(*args, **kwargs)[0]

    def plan_with_label(self, *args: P.args, **kwargs: P.kwargs) -> tuple[Callable[[], R], str]:
        """Build and run a plan, returning its callable and the label of the body that accepted these operands."""
        device, problem = self._site(*args, **kwargs)
        if (current_stream.get() or device.default_stream).capturing:
            run = partial(self.portable, *args, **kwargs)
            run()
            return run, self.own
        bodies = self._bodies(device, problem[2])
        refusal: Exception | None = None
        if (kept := self.planned.get(problem)) is not None:
            try:
                run = self._prepared(kept, args, kwargs)
                run()
                return run, self.labels.get(kept, self.own)
            except REFUSALS as refused:
                log.info("%s: %s cannot plan this call: %s", self.name, _named(kept), refused)
                refusal = refused
                bodies = [body for body in bodies if body is not kept]
        runs: dict[Callable[P, R], Callable[[], R]] = {}
        for body in bodies:
            try:
                run = self._prepared(body, args, kwargs)
                run()
                runs[body] = run
            except REFUSALS as refused:
                log.info("%s: %s leaves the plan: %s", self.name, _named(body), refused)
                refusal = refused
        if not runs and refusal is not None:
            raise refusal
        seconds = {body: _fastest(run, device.sync) for body, run in runs.items()} if len(runs) > 1 else {}
        fastest = self._first_within(seconds) if seconds else next(iter(runs))
        preferred = self.planned.setdefault(problem, fastest)
        selected = preferred if preferred in runs else fastest
        log.info(
            "%s: %s plans %s of %s", self.name, problem[0], _named(selected), {_named(b): s for b, s in seconds.items()}
        )
        run = runs[selected]
        if seconds:
            run()
        return run, self.labels.get(selected, self.own)

    def _prepared(self, body: Callable[P, R], args: tuple, kwargs: dict) -> Callable[[], R]:
        """What runs `body` on these arguments: its prepared form where it has one, else the body with the arguments."""
        if (prepare := self.plans.get(body) or (self.prepare if body is self.portable else None)) is not None:
            return prepare(*args, **kwargs)
        return partial(body, *args, **kwargs)

    def _first_within(self, seconds: dict[Callable[P, R], float]) -> Callable[P, R]:
        """The first body in the order of the bodies, vendor ones first, whose time is within `TIE` of the fastest."""
        return next(body for body in seconds if seconds[body] <= min(seconds.values()) * TIE)

    @property
    def name(self) -> str:
        return _named(self.portable)

    def route(self, *args: P.args, **kwargs: P.kwargs) -> str:
        """The body the calls of this problem run, by name; empty before its first call."""
        _, problem = self._site(*args, **kwargs)
        return _named(self.chosen[problem]) if problem in self.chosen else ""

    def label(self, *args: P.args, **kwargs: P.kwargs) -> str:
        """The label of the body the calls of this problem run: the pin's where one limits the call to a body, the
        measured winner's after the first call, and empty before."""
        device, problem = self._site(*args, **kwargs)
        if (kept := self.chosen.get(problem)) is not None:
            return self.labels.get(kept, self.own)
        if (pinned := problem[2]) is not None and (named := self._bodies(device, pinned)) != [self.portable]:
            return self.labels[named[0]]
        return ""

    def planned_label(self, *args: P.args, **kwargs: P.kwargs) -> str:
        """The preferred body of the problem class. A particular operand layout may require another body."""
        _, problem = self._site(*args, **kwargs)
        if (kept := self.planned.get(problem)) is not None:
            return self.labels.get(kept, self.own)
        return self.label(*args, **kwargs)


def _named[**P, R](body: Callable[P, R]) -> str:
    return f"{body.__module__}.{getattr(body, '__qualname__', type(body).__name__)}"


def mode_pin() -> str | None:
    """The body `lib.mode` pins a host function to, or None to let the fastest take it."""
    mode = current_settings().lib.mode
    return None if mode == "auto" else mode
