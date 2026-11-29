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
from ..runtime.api import Device, place
from .candidates import Declined

log = logging.getLogger(__name__)
REFUSALS = (Declined, CaptureError, NotImplementedError)
RUNS = 3
WINDOW = 0.005


def size_classes[**P](*values: P.args, **named: P.kwargs) -> Hashable:
    """A call as the choice of its body reads it: each tensor's element type and the size class of each extent, every
    other argument as it is."""
    return tuple(
        (value.dtype, tuple(extent.bit_length() for extent in value.shape)) if isinstance(value, Tensor) else value
        for value in (*values, *named.values())
    )


def _fastest(run: Callable[[], None], wait: Callable[[], None]) -> float:
    """The seconds of the fastest of up to `RUNS` runs of `run`, each waited for, stopping once `WINDOW` has passed."""
    best, spent = float("inf"), 0.0
    for _ in range(RUNS):
        wait()
        start = perf_counter()
        run()
        wait()
        seconds = perf_counter() - start
        best, spent = min(best, seconds), spent + seconds
        if spent > WINDOW:
            break
    return best


@dataclass(slots=True, eq=False)
class General[**P, R]:
    """A host function of device tensors with one body a class of device, as a kernel's `.on` has for its code. The
    decorated function is the portable body, krn's own kernels. `@name.on(condition)` adds a body for the devices its
    condition holds on, which calls a vendor library (`krn.lang.<vendor>.<library>`) and raises `Declined` for the
    arguments the library does not take. A call runs the fastest body that takes its arguments: the first call of a
    problem runs each body once to make its plans, times one more run of each with the device waited for, and keeps
    the fastest for the later calls of the problem. The portable body's refusal is the call's when no body takes it."""

    portable: Callable[P, R]
    key: Callable[P, Hashable] | None = None
    nodes: list[tuple[Condition, Callable[P, R]]] = field(default_factory=list)
    chosen: BoundedMap[Hashable, Callable[P, R]] = field(default_factory=BoundedMap)

    def on(self, condition: Level | Condition | UnionType | Vendor) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """A body for the devices `condition` holds on, with the portable body's parameters."""
        key = Condition.of(condition)

        def register(body: Callable[P, R]) -> Callable[P, R]:
            self.nodes.append((key, body))
            return body

        return register

    def _site(self, *args: P.args, **kwargs: P.kwargs) -> tuple[Device, Hashable]:
        """The device the call's tensors live on, a struct of tensors counted as for a launch, and the problem the
        call is there."""
        device = place(
            value
            for value in (*args, *kwargs.values())
            if isinstance(value, Tensor) or (is_dataclass(value) and not isinstance(value, type))
        )
        return device, (device.target.arch, (self.key or size_classes)(*args, **kwargs))

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        device, problem = self._site(*args, **kwargs)
        bodies = [body for condition, body in self.nodes if condition.matches(device.target)] + [self.portable]

        def taking(bodies: Sequence[Callable[P, R]], *, first: bool = False) -> dict[Callable[P, R], R]:
            """Run each of `bodies` once, only up to the first that takes the call when `first`, and return the result
            of each that took it. With none, the refusal of the last body, the portable one, is raised."""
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

        if problem in self.chosen:
            kept = self.chosen[problem]
            try:
                return kept(*args, **kwargs)
            except Declined as declined:  # the layout of this call's operands only: the next body that takes them
                log.info("%s: %s declines this call: %s", self.name, _named(kept), declined)
                return next(iter(taking([body for body in bodies if body is not kept], first=True).values()))
        results = taking(bodies)

        def run(body: Callable[P, R]) -> None:
            results[body] = body(*args, **kwargs)

        seconds = {body: _fastest(partial(run, body), device.sync) for body in results} if len(results) > 1 else {}
        fastest = min(seconds, key=seconds.__getitem__) if seconds else next(iter(results))
        kept = self.chosen.setdefault(problem, fastest)
        log.info("%s: %s takes %s of %s", self.name, problem, _named(kept), {_named(b): s for b, s in seconds.items()})
        return results[kept]

    @property
    def name(self) -> str:
        return _named(self.portable)

    def route(self, *args: P.args, **kwargs: P.kwargs) -> str:
        """The body the calls of this problem run, by name; empty before its first call."""
        _, problem = self._site(*args, **kwargs)
        return _named(self.chosen[problem]) if problem in self.chosen else ""


def _named[**P, R](body: Callable[P, R]) -> str:
    return f"{body.__module__}.{getattr(body, '__qualname__', type(body).__name__)}"
