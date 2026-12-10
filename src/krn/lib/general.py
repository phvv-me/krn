import gc
import logging
from collections.abc import Callable, Generator, Hashable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, is_dataclass
from functools import partial
from time import perf_counter
from types import UnionType

from .._internals.budget import BoundedMap
from ..errors import CaptureError
from ..facts.targets import Condition, Level, Vendor
from ..frontend.tensor import Tensor
from ..runtime.api import Device, current_device, current_stream, place
from ..runtime.held_calls import active
from ..runtime.settings import current_settings
from .candidates import Declined
from .constants import CONTEST_MILLISECONDS, FAR, MILLISECONDS_PER_SECOND
from .held import Held, Returned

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
# The bytes of results a round may keep queued. Batches of 256 and 1,024 calls of the 16M cumsum, each keeping its
# 64 MiB result, put 80 GiB of Thor's unified memory in the driver's pool, and every memory-bound kernel then ran 1.44
# times slower for about 0.1 s after the contest, where the panel times the call (546 us, 780 in 25 of 28 processes).
QUEUED = 1 << 32


def size_classes[**P](*values: P.args, **named: P.kwargs) -> Hashable:
    """A call as the choice of its body reads it: each tensor's element type and the size class of each extent, every
    other argument as it is."""
    return tuple(
        (value.dtype, tuple(extent.bit_length() for extent in value.shape)) if isinstance(value, Tensor) else value
        for value in (*values, *named.values())
    )


def _alone[R: Returned](repeats: Held[R], args: tuple, kwargs: dict) -> R:
    """`repeats` called outside the recording of the held call that times it, so it records alone."""
    token = active.set(None)
    try:
        return repeats(*args, **kwargs)
    finally:
        active.reset(token)


class _Steady[R]:
    """The seconds a call of a body takes in steady state, timed a round at a time.

    The seconds of one call waited for size a batch of calls that lasts `BATCH`, and the `made` bytes of the result a
    call returns bound it: each queued call keeps its result until it runs, and a round queues four batches at once
    (`QUEUED`). A library's first calls are slow (MPSGraph's take 40 calls to settle), so `WARM` calls are made first
    unless they would take longer than `BUDGET`. Rounds (`_round`) are then timed until two in a row are no faster than
    the best."""

    def __init__(self, run: Callable[[], R], wait: Callable[[], None], first: float, made: int) -> None:
        self.timed = partial(_timed, run, wait)
        paced = LONG if first < SHORT else int(BATCH / first)
        self.calls = max(1, min(LONG, paced, QUEUED // (4 * made) if made else LONG))
        for _ in range(min(-(-WARM // self.calls), int(BUDGET / (self.calls * first)))):
            self.timed(self.calls)
        self.best, self.spent, self.settled = float("inf"), 0.0, 0

    @property
    def done(self) -> bool:
        return self.settled >= 2 or self.spent > BUDGET

    def round(self) -> None:
        seconds = _round(self.timed, self.calls)
        self.settled = self.settled + 1 if seconds >= self.best * SETTLED else 0
        self.best, self.spent = min(self.best, seconds), self.spent + seconds * 5 * self.calls


def _raced[B, R](runs: Mapping[B, Callable[[], R]], wait: Callable[[], None]) -> dict[B, float]:
    """Each run's seconds a call in steady state, the bodies' rounds timed in turn.

    A first run, which compiles what the body compiles, is not counted, and a body whose next run, timed, passes
    `CONTEST_MILLISECONDS` and is `FAR` times the fastest such run before it has lost, with that run its time. The
    others are warmed, then timed a round each in turn, so that a device whose clock follows its load times every body
    at one clock: timed one after the other, a contest that began after a compile timed the M4 Pro's first body at 338
    MHz and the next at 1578 (anatomy.md#anatomy-ab)."""
    lost: dict[B, float] = {}
    steady: dict[B, _Steady[R]] = {}
    fastest = float("inf")
    for body, run in runs.items():
        made = _made(run())
        wait()
        first = _timed(run, wait, 1)
        if first > max(FAR * fastest, CONTEST_MILLISECONDS / MILLISECONDS_PER_SECOND):
            lost[body] = first
        else:
            steady[body] = _Steady(run, wait, first, made)
        fastest = min(fastest, first)
    for _ in range(ROUNDS):
        for timing in steady.values():
            if not timing.done:
                timing.round()
    return {body: lost[body] if body in lost else steady[body].best for body in runs}


def _made[R](result: R) -> int:
    """The bytes of the tensors `result` holds."""
    match result:
        case Tensor():
            return result.view.span_bytes
        case tuple():
            return sum(_made(part) for part in result)
        case _:
            return 0


def _round(timed: Callable[[int], float], calls: int) -> float:
    """One round's seconds a call, from `timed`, which times so many calls and the wait after them.

    A round of a body shorter than a batch times a batch and one four times as long, and takes the difference over the
    extra calls, which leaves out the wait that ends each (a quarter of a millisecond, as long as a small product); a
    longer body is timed on one call."""
    if calls == 1:
        return timed(1)
    short, long = timed(calls), timed(4 * calls)
    return (long - short) / (3 * calls) if long > short else long / (4 * calls)


def _holds[R](run: Callable[[], R], wait: Callable[[], None]) -> bool:
    """Whether a body holds the device past `CONTEST_MILLISECONDS` in the faster of two timed runs.

    The run that made its plans is not counted, and a library's second call can still be slow."""
    return min(_timed(run, wait, 1), _timed(run, wait, 1)) * MILLISECONDS_PER_SECOND > CONTEST_MILLISECONDS


def _timed[R](run: Callable[[], R], wait: Callable[[], None], calls: int) -> float:
    """The seconds `calls` runs take, the device waited for after the last and the cyclic collector off."""
    with _uncollected():
        start = perf_counter()
        for _ in range(calls):
            run()
        wait()
        return perf_counter() - start


@contextmanager
def _uncollected() -> Generator[None]:
    """The cyclic collector off for a timing, as `timeit` keeps it, and back as it was after.

    A full collection walks every object a process tracks, a million after a compile, which takes 0.3 s on a Grace
    core, and one inside a batch read as the body's time."""
    collecting = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if collecting:
            gc.enable()


@dataclass(slots=True, eq=False)
class General[**P, R: Returned]:
    """A host function of device tensors with one body a class of device, as a kernel's `.on` has for its code. The
    decorated function is the portable body, krn's own kernels. `@name.on(condition)` adds a body for the devices its
    condition holds on, which calls a vendor library (`krn.lang.<vendor>.<library>`) and raises `Declined` for the
    arguments the library does not take. A call runs the fastest body that takes its arguments: the first call of a
    problem runs each body once to make its plans, times one more run of each with the device waited for, and keeps
    the fastest for the later calls of the problem. A held function's first call (`krn.lib.held`) times each body as
    the later calls run it, held by itself. A body whose timed run passes `CONTEST_MILLISECONDS` is kept
    without running the bodies after it, and a later body `FAR` times slower than the fastest before it is timed no
    further. The portable body's refusal is the call's when no body takes it.

    Every body has a label (`on(condition, label=...)`, the function's name by default; `own` for the portable one). A
    `pin` that names a label limits the call to that body, `"vendor"` to the bodies of the devices, and any other name
    leaves the call to the portable body, which refuses what it does not know. A call under graph capture runs the
    portable body, since nothing is timed or run twice while a graph records.

    A call runs where the library function that makes it placed its operands (`place` checked them there): on the
    device scope's device, else on the one its first tensor lives on. `device` names it from the arguments instead,
    as `matmul` does for its struct of operands."""

    portable: Callable[P, R]
    key: Callable[P, Hashable] | None = None
    pin: Callable[[], str | None] | None = None
    own: str = "ours"
    prepare: Callable[P, Callable[[], R]] | None = None
    device: Callable[P, Device] | None = None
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
        """The device the call runs on and the problem the call is there."""
        device = self._placed(args, kwargs)
        pinned = self.pin() if self.pin is not None else None
        return device, (device.target.arch, (self.key or size_classes)(*args, **kwargs), pinned)

    def _placed(self, args: tuple, kwargs: dict) -> Device:
        """Where the call runs: the `device` hook's device, else the device scope's, else the first tensor's.

        A call with no tensor runs where a launch would place its structs of tensors."""
        if self.device is not None:
            return self.device(*args, **kwargs)
        if (scope := current_device.get()) is not None:
            return scope
        values = (*args, *kwargs.values())
        for value in values:
            if isinstance(value, Tensor):
                return value.device
        return place(value for value in values if is_dataclass(value) and not isinstance(value, type))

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
                return next(iter(self._taking(others, args, kwargs, device.sync, first=True).values()))
        bodies = self._bodies(device, problem[2])
        results = self._taking(bodies, args, kwargs, device.sync)
        seconds = self._contest(results, args, kwargs, device.sync)
        fastest = self._first_within(seconds) if seconds else next(iter(results))
        preferred = self.chosen.setdefault(problem, fastest)
        selected = preferred if preferred in results else fastest
        log.info(
            "%s: %s takes %s of %s", self.name, problem[0], _named(selected), {_named(b): s for b, s in seconds.items()}
        )
        if selected is not next(reversed(results)):
            return selected(*args, **kwargs)
        return results[selected]

    def _contest(
        self, results: dict[Callable[P, R], R], args: tuple, kwargs: dict, wait: Callable[[], None]
    ) -> dict[Callable[P, R], float]:
        """Each body's steady seconds on these arguments, or none for one body; its last result stays, and the body
        that ran last is last in `results`, since the bodies' rounds run in turn and its writes are the ones that stand.

        In a held function's first call each body is timed held by itself, as the later calls run it: krn's own body
        replayed, and a body that calls a vendor library, which a replay cannot repeat, whole."""
        if len(results) < 2:
            return {}
        repeats = {body: Held(body) for body in results} if active.get() is not None else {}

        def run(body: Callable[P, R]) -> R:
            del results[body]
            results[body] = made = _alone(repeats[body], args, kwargs) if repeats else body(*args, **kwargs)
            return made

        return _raced({body: partial(run, body) for body in results}, wait)

    def _taking(
        self,
        bodies: Sequence[Callable[P, R]],
        args: tuple,
        kwargs: dict,
        wait: Callable[[], None],
        *,
        first: bool = False,
    ) -> dict[Callable[P, R], R]:
        """Run each of `bodies` once and return the result of each that took the call. The runs stop at the first body
        that takes it when `first`, else at the first whose next run, timed, holds the device past
        `CONTEST_MILLISECONDS` (the last body's is not timed, since no body follows it). With none, the refusal of the
        last body, the portable one, is raised."""
        results: dict[Callable[P, R], R] = {}
        refusal: Exception | None = None
        for body in bodies:
            try:
                results[body] = body(*args, **kwargs)
            except REFUSALS as refused:
                log.info("%s: %s leaves the call: %s", self.name, _named(body), refused)
                refusal = refused
                continue
            if first or (body is not bodies[-1] and _holds(partial(body, *args, **kwargs), wait)):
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
            except REFUSALS as refused:
                log.info("%s: %s leaves the plan: %s", self.name, _named(body), refused)
                refusal = refused
                continue
            runs[body] = run
            if body is not bodies[-1] and _holds(run, device.sync):
                break
        if not runs and refusal is not None:
            raise refusal
        seconds = _raced(runs, device.sync) if len(runs) > 1 else {}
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
