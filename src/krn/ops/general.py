import logging
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field, is_dataclass
from functools import partial, update_wrapper
from math import inf
from types import UnionType

from .. import tracing
from ..compiler.contract import Reproducibility
from ..errors import CaptureError
from ..facts.targets import Condition, Level, Target, Vendor
from ..frontend.tensor import Tensor
from ..runtime.api import Device, current_device, current_stream, place
from ..runtime.budget import BoundedMap
from ..runtime.settings import current_settings
from .candidates import Declined
from .constants import OWN
from .held import Returned

log = logging.getLogger(__name__)
REFUSALS = (Declined, CaptureError, NotImplementedError)


@dataclass(eq=False)
class General[**P, R: Returned]:
    """Choose a compatible body by static cost, retrying declined routes."""

    portable: Callable[P, R]
    costs: Callable[P, Mapping[str, float]] | None = None
    plan_costs: Callable[P, Mapping[str, float]] | None = None
    key: Callable[P, Hashable] | None = None
    pin: Callable[[], str | None] | None = None
    prefer: Callable[P, str | None] | None = None
    own: str = OWN
    prepare: Callable[P, Callable[[], R]] | None = None
    device: Callable[P, Device] | None = None
    nodes: list[tuple[Condition, Callable[P, R]]] = field(default_factory=list)
    labels: dict[Callable[P, R], str] = field(default_factory=dict)
    libraries: set[Callable[P, R]] = field(default_factory=set)
    plans: dict[Callable[P, R], Callable[P, Callable[[], R]]] = field(default_factory=dict)
    matching: dict[str, tuple[Callable[P, R], ...]] = field(default_factory=dict)
    kept: BoundedMap[Hashable, list[Callable[P, R]]] = field(default_factory=BoundedMap)

    @property
    def name(self) -> str:
        return _named(self.portable)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        device = self._placed(args, kwargs)
        if (current_stream.get() or device.default_stream).capturing:
            if tracing.active():
                with tracing.observe("capture", self.name, device.target.arch, self.own):
                    return self.portable(*args, **kwargs)
            return self.portable(*args, **kwargs)
        return self._taken(device, args, kwargs, lambda body: body(*args, **kwargs), planned=False)[1]

    def __post_init__(self) -> None:
        update_wrapper(self, self.portable, updated=())

    def _bodies(self, device: Device, args: tuple, kwargs: dict, *, planned: bool) -> list[Callable[P, R]]:
        """The bodies that may take a call on `device`, or a plan of it, in the order it tries them.

        A call whose `key` equals an earlier one's takes that call's order."""
        target = device.target
        pinned = self.pin() if self.pin is not None else None
        if self.key is None:
            return self._keeping(self._ordered(target, pinned, args, kwargs, planned=planned))
        site = (target.arch, pinned, planned, self.key(*args, **kwargs))
        if (kept := self.kept.get(site)) is None:
            kept = self.kept[site] = self._ordered(target, pinned, args, kwargs, planned=planned)
        return self._keeping(kept)

    def _holding(self, target: Target) -> tuple[Callable[P, R], ...]:
        """The vendor bodies whose condition holds on `target`, as they were added."""
        if (bodies := self.matching.get(target.arch)) is None:
            bodies = self.matching[target.arch] = tuple(
                body for condition, body in self.nodes if condition.matches(target)
            )
        return bodies

    def _keeping(self, bodies: list[Callable[P, R]]) -> list[Callable[P, R]]:
        """The `bodies` that meet the scope's numeric request.

        A vendor's library promises its own arithmetic alone, so it leaves a scope that asks for more."""
        numerics = current_settings().numerics
        if numerics.reproducibility is Reproducibility.NATIVE and not numerics.invariance:
            return bodies
        if kept := [body for body in bodies if body not in self.libraries]:
            return kept
        raise Declined(
            f"dispatch.mode pins {self.name} to {self.labels[bodies[0]]}, a vendor's library, which cannot promise "
            f"reproducibility={numerics.reproducibility} or an invariance: leave the mode at auto, or ask for native"
        )

    def _ordered(
        self, target: Target, pinned: str | None, args: tuple, kwargs: dict, *, planned: bool
    ) -> list[Callable[P, R]]:
        """The bodies of `target` in the order a call tries them.

        A pin limits the candidates. Otherwise a shape preference leads, followed by cost and registration order."""
        bodies = self._holding(target)
        if pinned == "vendor":
            return list(bodies) or [self.portable]
        if pinned is not None:
            return [body for body in bodies if self.labels[body] == pinned] or [self.portable]
        ordered = [*bodies, self.portable]
        rule = self.plan_costs or self.costs if planned else self.costs
        if rule is not None and (costs := rule(*args, **kwargs)):
            ordered.sort(key=lambda body: costs.get(self.labels.get(body, self.own), inf))
        if self.prefer is not None and (first := self.prefer(*args, **kwargs)) is not None:
            ordered.sort(key=lambda body: self.labels.get(body, self.own) != first)
        return ordered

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

    def _prepared(self, body: Callable[P, R], args: tuple, kwargs: dict) -> Callable[[], R]:
        """What runs `body` on these arguments: its prepared form where it has one, else the body with the arguments."""
        if (prepare := self.plans.get(body) or (self.prepare if body is self.portable else None)) is not None:
            return prepare(*args, **kwargs)
        return partial(body, *args, **kwargs)

    def _taken[T](
        self, device: Device, args: tuple, kwargs: dict, take: Callable[[Callable[P, R]], T], *, planned: bool
    ) -> tuple[Callable[P, R], T]:
        """The first body that takes the call and what `take` made of it.

        When every body refuses, the portable body's refusal is the call's, since it names what the call lacks, or the
        last body's where a pin left the portable one out."""
        refusals: dict[Callable[P, R], Exception] = {}
        for body in self._bodies(device, args, kwargs, planned=planned):
            try:
                if tracing.active():
                    label = self.labels.get(body, self.own)
                    with tracing.observe(
                        "plan" if planned else "dispatch", self.name, device.target.arch, label, REFUSALS
                    ):
                        return body, take(body)
                return body, take(body)
            except REFUSALS as refused:
                refusals[body] = refused
                if log.isEnabledFor(logging.INFO):
                    log.info("%s: %s leaves the call: %s", self.name, _named(body), refused)
        raise refusals.get(self.portable) or next(reversed(refusals.values()))

    def label(self, *args: P.args, **kwargs: P.kwargs) -> str:
        """The label of the body the rules name for this call, before or after it is made. A body may still decline
        the layout of a call's operands, which leaves that call to the next."""
        return self.labels.get(self._bodies(self._placed(args, kwargs), args, kwargs, planned=False)[0], self.own)

    def labels_for(self, *args: P.args, **kwargs: P.kwargs) -> tuple[str, ...]:
        """The bodies a call would try, in order."""
        bodies = self._bodies(self._placed(args, kwargs), args, kwargs, planned=False)
        return tuple(self.labels.get(body, self.own) for body in bodies)

    def on(
        self,
        condition: Level | Condition | UnionType | Vendor,
        label: str | None = None,
        prepare: Callable[P, Callable[[], R]] | None = None,
        *,
        library: bool = False,
    ) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """A body for the devices `condition` holds on, with the portable body's parameters.

        prepare: what `plan` calls for the body in place of it, which returns what to run.
        library: the body calls a vendor's library, so only a scope with native arithmetic takes it."""
        key = Condition.of(condition)

        def register(body: Callable[P, R]) -> Callable[P, R]:
            self.nodes.append((key, body))
            self.labels[body] = label or _named(body).rpartition(".")[2]
            self.matching.clear()
            self.kept = BoundedMap()
            if prepare is not None:
                self.plans[body] = prepare
            if library:
                self.libraries.add(body)
            return body

        return register

    def plan(self, *args: P.args, **kwargs: P.kwargs) -> Callable[[], R]:
        """The call of these arguments made once and kept: what it returns runs the same body on these arguments again
        with nothing else done. A body registered with a `prepare` function of its parameters (`on(..., prepare=...)`,
        the General's own `prepare` for the portable body) gets it called, which returns what to run: the objects the
        body builds on every call (a library's kernel, a descriptor, a graph) made once. The plan has run once when it
        is made. The tensors are the call's, so the plan reads and writes them as they are when it runs."""
        return self.plan_with_label(*args, **kwargs)[0]

    def plan_with_label(self, *args: P.args, **kwargs: P.kwargs) -> tuple[Callable[[], R], str]:
        """Build and run a plan, returning its callable and the label of the body that accepted these operands."""
        device = self._placed(args, kwargs)
        if (current_stream.get() or device.default_stream).capturing:
            run = partial(self.portable, *args, **kwargs)
            run()
            return run, self.own

        def made(body: Callable[P, R]) -> Callable[[], R]:
            run = self._prepared(body, args, kwargs)
            run()
            return run

        body, run = self._taken(device, args, kwargs, made, planned=True)
        return run, self.labels.get(body, self.own)

    def route(self, *args: P.args, **kwargs: P.kwargs) -> str:
        """The body the rules name for this call, by name."""
        return _named(self._bodies(self._placed(args, kwargs), args, kwargs, planned=False)[0])


def _named[**P, R](body: Callable[P, R]) -> str:
    return f"{body.__module__}.{getattr(body, '__qualname__', type(body).__name__)}"


def mode_pin() -> str | None:
    """The body `dispatch.mode` pins a host function to, or None to let the rules name it."""
    mode = current_settings().dispatch.mode
    return None if mode == "auto" else mode
