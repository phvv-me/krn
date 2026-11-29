import contextvars
import sys
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import fields, is_dataclass, replace
from enum import Enum, auto
from functools import partial
from types import FunctionType, GenericAlias, MethodType, UnionType
from typing import TYPE_CHECKING, Literal, TypeGuard, cast, get_args, get_origin, overload

import numpy as np

from .. import receipts
from .._devices import DeviceLookupError, PlacementError
from .._internals import operation
from .._internals.annotations import annotated, evaluated, parts, signature
from ..compiler.dtypes import Dtype, as_dtype, is_sketch_type
from ..debug import Explanation
from ..facts.targets import Condition, Feature, Level, Target, Vendor
from ..runtime.api import (
    Device,
    Event,
    HostArgument,
    Launch,
    Returned,
    current_device,
    current_stream,
    devices,
    explain_placement,
    place,
)
from ..runtime.selectors import Bracketed, bracket_refusal
from ..runtime.settings import current_settings, retained
from ..types.method import Method
from ..types.numbers.scalar import Scalar
from .geometry import Blocks, Geometry, Items, Tiles
from .memory import Matrix, Tensor, Tensor3, Vector
from .records import STRUCT_FILE, Const, holds_numbers_only

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ..compiler.source import Location
    from ..runtime.launcher import Bound, Call, Hot, Launcher, Replay
    from ..runtime.settings import Settings


type Keyword = HostArgument | type[Scalar]
type View = tuple[type, tuple[int, ...], tuple[int, ...], str, str, int]
type Comparable = Keyword | str | tuple[Kernel, tuple[str, ...], tuple[tuple[str, str], ...]]
type Held = (
    tuple[weakref.ref[Tensor], tuple[View, Device]]
    | tuple[weakref.ref[DataclassInstance], None]
    | tuple[Binding, None]
    | tuple[type, Comparable]
)
type Rest = tuple[
    tuple[str, ...], Launch | None, Launch | None, Device | None, DataclassInstance | None, Device | None, Settings
]


class Kernel[**P, R = None, S = HostArgument, **Q = ...]:
    """A function that runs on the device. Capture decides its role from how it is used."""

    __slots__ = ("_extents", "_placed", "_routes", "_shape", "base", "binds", "fn", "key", "name", "ranks", "recents")

    @overload
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...
    @overload
    def __call__(self, *args: Q.args, **kwargs: Q.kwargs) -> R: ...
    @overload
    def __call__(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> R: ...
    def __call__[Return](
        self: Kernel[P, Return, S, Q],
        *args: HostArgument,
        launch: Geometry | None = None,
        **kwargs: Keyword,
    ) -> Return | None:
        """Launch on the device these arguments place it on, evaluating the body's iteration space on them."""
        if (placed := self._placed.get(None)) is None:
            placed = self._placed[None] = Placed(self, None)
        if receipts.session() is None:
            for hot in placed.hots:
                if hot.take(args, launch, kwargs):
                    return None
        return self._launch(placed, args, launch, kwargs)

    @retained
    def _launch[Return](
        self,
        placed: Placed[P, Return],
        args: tuple[HostArgument, ...],
        launch: Geometry | None,
        kwargs: Mapping[str, Keyword],
    ) -> Return:
        """The call's launch with one settings snapshot pinned throughout it."""
        return placed(*args, launch=launch, **kwargs)

    @overload
    def __getitem__(self, selector: Device | Items | Blocks) -> Placed[P, R]: ...
    @overload
    def __getitem__(self, selector: DataclassInstance | TileShape) -> Placed[Q, R]: ...
    def __getitem__[Return](
        self: Kernel[P, Return, S, Q], selector: Bracketed | TileShape
    ) -> Placed[P, Return] | Placed[Q, Return]:
        """One device, one launch geometry or one declared configuration per bracket, in either order."""
        if isinstance(selector, Device):
            if (placed := self._placed.get(selector)) is None:
                placed = self._placed[selector] = Placed(self, None, device=selector)
            return placed
        return self._bracketed(selector)

    @retained
    def _bracketed[Return](
        self: Kernel[P, Return, S, Q], selector: Bracketed | TileShape
    ) -> Placed[P, Return] | Placed[Q, Return]:
        if isinstance(selector, Kernel):
            raise TypeError(
                f"{self.name}: a kernel is not a bracket item; pass `{selector.name}` by its parameter name in the call"
            )
        return Placed(self, None)[selector]

    @retained
    def explain(self, *args: HostArgument, launch: Geometry | None = None) -> Explanation:
        return Placed(self, None).explain(*args, launch=launch)

    @retained
    def run_on_all_devices(
        self, *args: HostArgument, launch: Geometry | None = None, **kwargs: HostArgument
    ) -> dict[Device, dict[str, np.ndarray]]:
        """Launch on every device at once, one thread per device, each on copies of the NumPy arguments."""
        found = tuple(devices())
        if not found:
            raise DeviceLookupError(
                f"{self.name}: no device krn can launch on is present",
                "Launch on one device with kernel[device](...) once a usable device is present",
            )
        self._refuse_before_launch(found[0], launch, args, kwargs)
        with ThreadPoolExecutor(max_workers=len(found)) as pool:
            futures: dict[Device, Future[dict[str, np.ndarray]]] = {
                device: pool.submit(contextvars.copy_context().run, self._run_copies, device, launch, args, kwargs)
                for device in found
            }
        results, failures = self._collect(futures)
        if failures:
            raise BaseExceptionGroup(f"{self.name} failed on {len(failures)} of {len(found)} devices", failures)
        return results

    @staticmethod
    def _collect(
        futures: Mapping[Device, Future[dict[str, np.ndarray]]],
    ) -> tuple[dict[Device, dict[str, np.ndarray]], list[BaseException]]:
        """Each device's host copies, and the failures of the devices that raised."""
        results: dict[Device, dict[str, np.ndarray]] = {}
        failures: list[BaseException] = []
        for device, future in futures.items():
            if (error := future.exception()) is None:
                results[device] = future.result()
            else:
                error.add_note(f"on device {device.token}")
                failures.append(error)
        return results, failures

    def __init__(self, fn: Callable[P, R]) -> None:
        self.fn = fn
        self.name: str = getattr(fn, "__name__", type(fn).__name__)
        self._shape: tuple[int, type[DataclassInstance] | None] | None = None
        self.recents: tuple[Recent, ...] = ()
        self._extents: dict[str, tuple[int | None, ...]] | None = None
        self._placed: dict[Device | None, Placed[P, R]] = {}
        self._routes: dict[Location, Kernel] = {}
        self.base: FunctionType | None = None
        self.key: Condition | None = None
        self.binds: dict[str, frozenset[Dtype]] | None = None
        self.ranks: dict[str, int] | None = None

    @overload
    def on[T](self, body: Callable[..., T], /) -> Kernel[..., T]: ...
    @overload
    def on[T](
        self,
        condition: Level | Condition | UnionType | Vendor | None = None,
        /,
        *,
        requires: Iterable[Feature] = (),
        scalar: bool = False,
        method: Method | None = None,
    ) -> Callable[[Callable[..., T]], Kernel[..., T]]: ...
    def on[T](
        self,
        condition: Callable[..., T] | Level | Condition | UnionType | Vendor | None = None,
        /,
        *,
        requires: Iterable[Feature] = (),
        scalar: bool = False,
        method: Method | None = None,
    ) -> Kernel[..., T] | Callable[[Callable[..., T]], Kernel[..., T]]:
        """A node of this kernel: a body for the targets its condition holds on, and the dtypes its annotations name."""
        if not (condition is None or isinstance(condition, Level | Condition | UnionType | Vendor)):
            return self.on()(condition)
        if scalar or method is not None:
            raise operation.ShapeError(
                f"a node of the kernel `{self.name}` has no versions and no container kinds, so `scalar` and `method` "
                "are not its keywords: they qualify the nodes of an operation (`math.exp`)"
            )
        own = None if condition is None else Condition.of(condition)
        key = own if self.key is None else self.key if own is None else self.key & own

        def register(impl: Callable[..., T]) -> Kernel[..., T]:
            base = self.base or operation.function_of(self.fn)
            binds, ranks = operation.add_node(
                base,
                operation.function_of(impl),
                key=key,
                requires=frozenset(requires),
                inherited=self.binds or {},
                inherited_ranks=self.ranks,
            )
            node = Kernel(impl)
            node.base, node.key, node.binds, node.ranks = base, key, binds, ranks
            return node

        return register

    def routed(self, body: operation.Body) -> Kernel[P, R, S, Q]:
        """The kernel that runs a registered body of this kernel, under its name."""
        if body.site not in self._routes:
            kernel = Kernel(operation.specialization_function(body))
            kernel.name = self.name
            self._routes[body.site] = kernel
        return cast("Kernel[P, R, S, Q]", self._routes[body.site])

    def __get__(self, instance: DataclassInstance | None, owner: type | None = None) -> Kernel[..., R, S, Q]:
        """A kernel defined in a struct binds the receiver as its first argument, as a method does, so
        `Gain(factor=2).apply(x)` passes the struct as `self`. Read on the class, the kernel itself."""
        if instance is None:
            return self
        return cast("Kernel[..., R, S, Q]", MethodType(self, instance))

    def _refuse_before_launch(
        self, device: Device, launch: Launch | None, args: tuple[HostArgument, ...], kwargs: Mapping[str, HostArgument]
    ) -> None:
        """Refuse, once and in the caller's thread, what every device would refuse."""
        for argument in (*args, *kwargs.values()):
            _refuse_device_tensors(argument)
        Placed(self, None, device=device).bind(*args, launch=launch, **kwargs).refuse_aliases()

    def _run_copies(
        self, device: Device, launch: Launch | None, args: Iterable[HostArgument], kwargs: Mapping[str, HostArgument]
    ) -> dict[str, np.ndarray]:
        """One device's launch on its own copies of the NumPy arguments, returning the host copies it wrote."""
        current_stream.set(None)
        bound = Placed(self, None, device=device).bind(
            *(_copied(argument) for argument in args),
            launch=launch,
            **{name: _copied(argument) for name, argument in kwargs.items()},
        )
        bound.submit()
        return {
            ".".join(path): array
            for name, argument in bound.arguments.items()
            for path, array in _host_arrays((name,), argument)
            if path in bound.ir.written
        }

    def shape(self) -> tuple[int, type[DataclassInstance] | None]:
        """The parameter count, and the configuration struct of the first parameter when it has one."""
        if self._shape is None:
            parameters = tuple(signature(self.fn).parameters.values())
            first = evaluated(parameters[0].annotation, sys.modules[self.fn.__module__]) if parameters else None
            match get_origin(first) or first:
                case type() as struct if is_dataclass(struct) and any(
                    get_origin(evaluated(f.type, sys.modules[struct.__module__])) is Const for f in fields(struct)
                ):
                    self._shape = len(parameters), struct
                case _:
                    self._shape = len(parameters), None
        return self._shape

    def extents(self) -> dict[str, tuple[int | None, ...]]:
        """The dimensions each array annotation declares, by parameter: a literal dimension is its extent, and `int` or
        a missing dimension is None, which takes any extent. Read on the first use, as `shape` is."""
        if self._extents is None:
            module = sys.modules[self.fn.__module__]
            found: dict[str, tuple[int | None, ...]] = {}
            for name, parameter in signature(self.fn).parameters.items():
                annotation, _ = parts(annotated(parameter.annotation, module))
                if get_origin(annotation) in (Vector, Matrix, Tensor3, Tensor):
                    found[name] = tuple(_literal_extent(dim) for dim in get_args(annotation)[1:])
            self._extents = found
        return self._extents


def _literal_extent(dim: int | type | GenericAlias) -> int | None:
    """The extent of a dimension written `Literal[n]` or as a bare `n`; `int` and any other dimension is free."""
    value = get_args(dim)[0] if get_origin(dim) is Literal else dim
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class TileShape:
    """The tile sizes of a configured kernel, named by position: `k[TileShape(16, 16, 8)](a, b)` sets the kernel's
    configuration fields in their declared order, and a call without the bracket takes the struct's defaults."""

    __slots__ = ("sizes",)

    def __init__(self, *sizes: int) -> None:
        if not sizes or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in sizes):
            raise TypeError(f"TileShape takes one or more positive integer sizes, got {sizes!r}")
        self.sizes = sizes

    def __repr__(self) -> str:
        return f"TileShape{self.sizes!r}"


def _comparable(value: Keyword) -> Comparable:
    """What a call's value is held by, which a later call's value is compared with."""
    if isinstance(value, Kernel | bool | int) or is_sketch_type(value) or _integers_struct(value):
        return value
    if isinstance(value, partial) and isinstance(value.func, Kernel):
        return value.func, tuple(map(repr, value.args)), tuple((name, repr(v)) for name, v in value.keywords.items())
    return repr(value)


def _integers_struct(value: Keyword) -> bool:
    """Whether a call's value is a struct whose fields are all integers or booleans."""
    return (
        is_dataclass(value)
        and not isinstance(value, type)
        and all(type(field) in (int, bool) for field in vars(value).values())
    )


def numbers_partial(value: Keyword) -> bool:
    """Whether a value is a partial of a kernel that binds Python numbers only."""
    return (
        isinstance(value, partial)
        and isinstance(value.func, Kernel)
        and all(isinstance(item, bool | int | float | Scalar) for item in (*value.args, *value.keywords.values()))
    )


def tensors_partial(value: Keyword) -> TypeGuard[partial]:
    """Whether a value is a partial of a kernel that binds device tensors and Python numbers, a tensor among them."""
    if not isinstance(value, partial) or not isinstance(value.func, Kernel):
        return False
    bound = (*value.args, *value.keywords.values())
    return any(isinstance(item, Tensor) for item in bound) and all(
        isinstance(item, Tensor | bool | int | float | Scalar) for item in bound
    )


class Binding:
    """A partial of a kernel that binds device tensors (`tensors_partial`), as a kept launch holds it: the kernel by
    identity, the keyword names, each tensor weakly by identity and each number by type and text. Another partial of
    the same kernel over the same tensors and numbers is the same call, and `forget` hears of a tensor that died."""

    __slots__ = ("kernel", "names", "values")

    def __init__(self, bound: partial, forget: Callable[[weakref.ref[Tensor]], None] | None = None) -> None:
        self.kernel, self.names = bound.func, tuple(bound.keywords)
        self.values = tuple(
            weakref.ref(item, forget) if isinstance(item, Tensor) else (type(item), repr(item))
            for item in (*bound.args, *bound.keywords.values())
        )

    def binds(self, given: Keyword) -> bool:
        """Whether `given` is a partial of this kernel over these tensors and numbers."""
        if not isinstance(given, partial) or given.func is not self.kernel or tuple(given.keywords) != self.names:
            return False
        values = (*given.args, *given.keywords.values())
        return len(values) == len(self.values) and all(
            held() is value if isinstance(held, weakref.ref) else (type(value), repr(value)) == held
            for held, value in zip(self.values, values, strict=True)
        )


def holds_device_values(value: Keyword) -> TypeGuard[DataclassInstance]:
    """Whether a value is a @struct of device tensors and numbers, with a tensor among them: frozen, the very struct
    passes the same values to every launch, and another struct is another launch."""
    return (
        is_dataclass(value)
        and not isinstance(value, type)
        and hasattr(value, STRUCT_FILE)
        and not holds_numbers_only(value)
        and all(isinstance(getattr(value, f.name), Tensor | bool | int | float | Scalar) for f in fields(value))
    )


def view_key(tensor: Tensor) -> View:
    """A tensor's type and view but for its storage."""
    view = tensor.view
    return type(tensor), view.shape, view.byte_strides, view.dtype, view.device, view.byte_offset


RECENTS = 4  # the launches a kernel keeps: calls that alternate a few argument lists each meet their own


class Match(Enum):
    """How a call matches the kept one: with the same tensors, or with others of the same views."""

    EXACT = auto()
    SIMILAR = auto()


class Recent:
    """The launcher of a kernel's last call whose arguments all live on a device or are numbers or number types, with
    what chose it: each tensor held weakly by identity, since a tensor never moves, with its view and device, a struct
    of device tensors weakly by identity alone, each other argument by type and value, and `rest`, the keyword names,
    the geometry, the bracket's device and configuration, the device scope and the settings."""

    __slots__ = ("generation", "held", "launcher", "replay", "rest", "sharing")

    @staticmethod
    def _matched(held: Held, value: Keyword) -> Match | None:
        """How one value matches what holds it, or None."""
        if isinstance(binding := held[0], Binding):
            return Match.EXACT if binding.binds(value) else None
        if not isinstance(tensor := held[0], weakref.ref):
            return Match.EXACT if held[1] is value or held == (type(value), _comparable(value)) else None
        if tensor() is value:
            return Match.EXACT
        similar = isinstance(value, Tensor) and held[1] is not None and (view_key(value), value.device) == held[1]
        return Match.SIMILAR if similar else None

    @staticmethod
    def held_of(values: Iterable[Keyword]) -> tuple[Held, ...] | None:
        """How a call's arguments are held: None when a host array or a struct of host arrays places one, which may
        copy."""
        held: list[Held] = []
        for value in values:
            if isinstance(value, Tensor):
                held.append((weakref.ref(value), (view_key(value), value.device)))
            elif holds_device_values(value):
                held.append((weakref.ref(value), None))
            elif tensors_partial(value):
                held.append((Binding(value), None))
            elif (
                isinstance(value, bool | int | float | Kernel)
                or is_sketch_type(value)
                or (is_dataclass(value) and not isinstance(value, type) and holds_numbers_only(value))
                or numbers_partial(value)
            ):
                held.append((type(value), _comparable(value)))
            else:
                return None
        return tuple(held)

    def __init__(self, held: tuple[Held, ...], rest: Rest, launcher: Launcher, values: Iterable[Keyword]) -> None:
        self.held, self.rest, self.launcher = held, rest, launcher
        self.sharing = _sharing(values)
        self.replay: Replay | None = None
        self.generation = operation.generation()

    def again(self, values: tuple[Keyword, ...], rest: Rest) -> bool:
        """Queue the prepared launch on a call of `values` that matches this one, or return False."""
        if (replay := self.replay) is None or self.match(values, rest) is None:
            return False
        return self.launcher.replay(replay, replay.operands(values))

    def match(self, values: tuple[Keyword, ...], rest: Rest) -> Match | None:
        """How a call of `values` matches the kept one, or None."""
        if rest != self.rest or len(values) != len(self.held) or self.generation != operation.generation():
            return None
        if all(map(_is_held, self.held, values, strict=True)):
            return Match.EXACT
        found = [self._matched(held, value) for held, value in zip(self.held, values, strict=True)]
        if None in found:
            return None
        if Match.SIMILAR not in found:
            return Match.EXACT
        return Match.SIMILAR if self.sharing == _sharing(values) else None


def _is_held(held: Held, value: Keyword) -> bool:
    """Whether `value` is the very object `held` holds: the same tensor, or the same number or type."""
    holder, key = held
    return key is value or (type(holder) is weakref.ref and holder() is value)


def _sharing(values: Iterable[Keyword]) -> tuple[int, ...]:
    """For each tensor among `values`, those a partial binds included, the position of the first one on its storage:
    which arguments share bytes. Two calls whose tensors have the same views and share storage alike are the same
    launch."""
    storages = [
        id(tensor.allocation)
        for value in values
        for tensor in ((*value.args, *value.keywords.values()) if isinstance(value, partial) else (value,))
        if isinstance(tensor, Tensor)
    ]
    return tuple(storages.index(storage) for storage in storages)


class Placed[**P, R]:
    """A kernel whose device, launch geometry or configuration a bracket names, and the call supplies the rest: `k(x)`
    runs where `x` lives, `k[d](x)` on `d`, `k[cfg](x)` with `cfg`."""

    @retained
    def _launcher(
        self, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: Mapping[str, Keyword]
    ) -> Launcher:
        """The launcher of one call, on the device its arguments place it on."""
        rest, values = self._rest(launch, kwargs), (*args, *kwargs.values())
        for recent in self.kernel.recents:
            if recent.match(values, rest) is not None:
                return recent.launcher
        named = self.launch if launch is None else launch
        blocks = named.blocks if isinstance(named, Tiles) else named
        arguments = (*args, *self._values(kwargs).values())
        configuration = self.configuration if self.configuration is not None else self._default(len(arguments))
        launcher = place(arguments, self.device).launcher(self.kernel, blocks, configuration, self._types(kwargs))
        if (held := Recent.held_of(values)) is not None:
            self.kernel.recents = (Recent(held, rest, launcher, values), *self.kernel.recents[: RECENTS - 1])
        return launcher

    def _warm(self, recent: Recent, call: Call) -> None:
        """Make the hot launch of a call the kept prepared launch just served, once it is worth making."""
        if (replay := recent.replay) is None or any(replay is cold for cold in self._cold):
            return
        args, launch, kwargs = call
        values = (*args, *kwargs.values())
        if recent.match(values, self._rest(launch, kwargs)) is not Match.EXACT:
            ids = tuple(map(id, values))
            seen, self._seen = ids in self._seen, (ids, *self._seen[: RECENTS - 1])
            if not seen:
                return
        made = recent.launcher.hot(replay, call)
        if made is not None:
            self.hots = (made, *self.hots[: RECENTS - 1])
        else:
            self._cold = (replay, *self._cold[: RECENTS - 1])

    def _rest(self, launch: Launch | None, kwargs: Mapping[str, Keyword]) -> Rest:
        """What chooses a call's launcher besides its values (`Recent`)."""
        if launch is not None and self.launch is not None:
            raise TypeError(
                f"{self.kernel.name}: the launch geometry is named twice, in the bracket and as launch=; name it once"
            )
        return (
            tuple(kwargs),
            launch,
            self.launch,
            self.device,
            self.configuration,
            current_device.get(),
            current_settings(),
        )

    def _type_names(self) -> frozenset[str]:
        """The names of the kernel's own type parameters, which a call may bind by keyword."""
        return frozenset(parameter.__name__ for parameter in getattr(self.kernel.fn, "__type_params__", ()))

    def _types(self, kwargs: Mapping[str, Keyword]) -> dict[str, Dtype]:
        """The keywords that name a type parameter, as the number types they stand for: `A=T.f16` binds `A`."""
        names = self._type_names()
        found: dict[str, Dtype] = {}
        for name, value in kwargs.items():
            if name not in names:
                continue
            try:
                found[name] = as_dtype(value)
            except TypeError:
                raise TypeError(
                    f"{self.kernel.name}: the type parameter {name} takes a number type such as T.f16, not {value!r}"
                ) from None
        return found

    def _values(self, kwargs: Mapping[str, Keyword]) -> dict[str, HostArgument]:
        """The keywords that bind a parameter of the call."""
        names = self._type_names()
        values: dict[str, HostArgument] = {}
        for name, value in kwargs.items():
            if isinstance(value, type):
                if name not in names:
                    message = f"{self.kernel.name}() got an unexpected keyword argument '{name}'"
                    raise TypeError(
                        f"{message}: a number type binds a type parameter, and the kernel has none of that name"
                    )
            elif name not in names:
                values[name] = value
        return values

    @overload
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...
    @overload
    def __call__(self, *args: HostArgument, launch: Launch | None = None, **kwargs: Keyword) -> R: ...
    def __call__[Return](
        self: Placed[P, Return], *args: HostArgument, launch: Launch | None = None, **kwargs: Keyword
    ) -> Return:
        if (active := receipts.session()) is not None:
            return cast("Return", active.launched(self, args, launch, kwargs))
        for hot in self.hots:
            if hot.take(args, launch, kwargs):
                return cast("Return", None)
        return cast("Return", self.run(args, launch, kwargs))

    def run(self, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: Mapping[str, Keyword]) -> Returned:
        """Launch one call, through one of the kernel's last encoded launches when this one matches it."""
        values, rest = (*args, *kwargs.values()), self._rest(launch, kwargs)
        for recent in self.kernel.recents:
            if recent.again(values, rest):
                self._warm(recent, (args, launch, kwargs))
                return None
        launcher = self._launcher(args, launch, kwargs)
        bound = self._values(kwargs)
        returned = launcher(*args, **bound)
        for recent in self.kernel.recents:
            if recent.replay is None and recent.match(values, rest) is Match.EXACT:
                recent.replay = launcher.replay_of(args, bound, tuple(kwargs))
                break
        return returned

    def __getitem__(self, selector: Bracketed | TileShape) -> Placed[P, R]:
        """The same kernel with one more thing named: a device, a launch geometry or the declared record."""
        match selector:
            case Device():
                self._once("device", self.device, selector)
                return Placed[P, R](self.kernel, self.launch, device=selector, configuration=self.configuration)
            case Items() | Blocks():
                self._once("launch geometry", self.launch, selector)
                return Placed[P, R](self.kernel, selector, device=self.device, configuration=self.configuration)
        configuration = self._configured(selector)
        return Placed[P, R](self.kernel, self.launch, device=self.device, configuration=configuration)

    def _configured(self, selector: Bracketed | TileShape) -> DataclassInstance:
        """The record a bracket names: the declared struct itself, or the one a `TileShape` fills by position."""
        declared = self.kernel.shape()[1]
        if isinstance(selector, TileShape):
            self._once("configuration", self.configuration, selector)
            return self._shaped(selector, declared)
        if declared is not None and isinstance(selector, declared):
            self._once("configuration", self.configuration, selector)
            return selector
        raise bracket_refusal(selector)

    def __init__[S, **Q](
        self,
        kernel: Kernel[P, R, S, Q],
        launch: Launch | None,
        *,
        device: Device | None = None,
        configuration: DataclassInstance | None = None,
    ) -> None:
        self.kernel, self.launch = cast("Kernel[P, R]", kernel), launch
        self.device, self.configuration = device, configuration
        self.hots: tuple[Hot, ...] = ()
        self._cold: tuple[Replay, ...] = ()
        self._seen: tuple[tuple[int, ...], ...] = ()

    def _default(self, count: int) -> DataclassInstance | None:
        """The struct's defaults, when a call of `count` arguments leaves the configuration out."""
        arity, declared = self.kernel.shape()
        if declared is None or count != arity - 1:
            return None
        try:
            return current_settings().configuration(self.kernel.name, declared)
        except TypeError:
            raise TypeError(
                f"{self.kernel.name}: configuration needs arguments; write {self.kernel.name}[Config(...)](...)"
            ) from None

    def _shaped(self, shape: TileShape, declared: type | None) -> DataclassInstance:
        """The configuration a tile shape names: its sizes take the configuration fields in their declared order."""
        if declared is None or not is_dataclass(declared):
            raise TypeError(
                f"{self.kernel.name}: a TileShape needs a kernel whose first parameter is a @struct of Const fields; "
                f"{self.kernel.name} has none"
            )
        names = [field.name for field in fields(declared)]
        if len(names) != len(shape.sizes):
            raise TypeError(
                f"{self.kernel.name}: TileShape takes {len(names)} sizes ({', '.join(names)}), got {len(shape.sizes)}"
            )
        return declared(**dict(zip(names, shape.sizes, strict=True)))

    def _once(
        self, kind: str, named: Device | Launch | DataclassInstance | None, selector: Bracketed | TileShape
    ) -> None:
        """Refuse a second bracket of one kind, naming both the one already held and the one given."""
        if named is not None:
            raise TypeError(
                f"{self.kernel.name}: a second bracket names {selector!r} where {named!r} is already named; "
                f"keep one {kind}"
            )

    @overload
    def bind(self, *args: P.args, **kwargs: P.kwargs) -> Bound[P]: ...
    @overload
    def bind(self, *args: HostArgument, launch: Launch | None, **kwargs: Keyword) -> Bound[P]: ...
    def bind(self, *args: HostArgument, launch: Launch | None = None, **kwargs: Keyword) -> Bound[P]:
        return self._launcher(args, launch, kwargs).bind(*args, **self._values(kwargs))

    @overload
    def explain(self, *args: P.args, **kwargs: P.kwargs) -> Explanation: ...
    @overload
    def explain(self, *args: HostArgument, launch: Launch | None = None, **kwargs: Keyword) -> Explanation: ...
    def explain(self, *args: HostArgument, launch: Launch | None = None, **kwargs: Keyword) -> Explanation:
        """The explanation on the device the call would place it on."""
        values = self._values(kwargs)
        placement = explain_placement((*args, *values.values()), self.device)
        if placement.refusal:
            return Explanation.refused(self.kernel.name, placement.rows())
        explanation = self._launcher(args, launch, kwargs).explain(*args, **values)
        return replace(explanation, placement=(*placement.rows(), *explanation.placement))

    @overload
    def submit(self, *args: P.args, **kwargs: P.kwargs) -> Event: ...
    @overload
    def submit(self, *args: HostArgument, launch: Launch | None, **kwargs: Keyword) -> Event: ...
    def submit(self, *args: HostArgument, launch: Launch | None = None, **kwargs: Keyword) -> Event:
        return self._launcher(args, launch, kwargs).submit(*args, **self._values(kwargs))


def _copied(argument: HostArgument) -> HostArgument:
    """A host argument with every NumPy array copied, struct fields included."""
    match argument:
        case np.ndarray():
            return argument.copy()
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            return replace(argument, **{f.name: _copied(getattr(argument, f.name)) for f in fields(argument) if f.init})
        case _:
            return argument


def _refuse_device_tensors(argument: HostArgument) -> None:
    """Refuse a device tensor anywhere in a host argument, struct fields included."""
    match argument:
        case Tensor():
            raise PlacementError(
                "a device tensor lives on one device, so run_on_all_devices takes host arrays",
                "Pass the NumPy array, or launch on one device with kernel[device](...)",
            )
        case partial():
            raise PlacementError(
                "a partial binds arrays that every device would share, so run_on_all_devices takes no partial",
                "Pass the arrays as the kernel's own arguments, or launch on one device with kernel[device](...)",
            )
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            for field in fields(argument):
                _refuse_device_tensors(getattr(argument, field.name))


def _host_arrays(path: tuple[str, ...], argument: HostArgument) -> Iterator[tuple[tuple[str, ...], np.ndarray]]:
    """Each NumPy array of a host argument with its path of names, struct fields included."""
    match argument:
        case np.ndarray():
            yield path, argument
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            for field in fields(argument):
                yield from _host_arrays((*path, field.name), getattr(argument, field.name))


def kernel[**P, R](fn: Callable[P, R]) -> Kernel[P, R]:
    """The one decorator of device code; capture finds out from the uses whether a function is an entry point, a callee,
    configured or folded."""
    return Kernel(fn)


target: Target = Target.of("sm_90a")


def static_assert(condition: bool, message: str) -> None:
    """Fail the capture with the user's file and line when the condition is false. The condition must be constant."""


def static_warn(condition: bool, message: str) -> None:
    """Warn at capture, once per kernel specialization, when the condition is false."""


def requires[F](*features: Feature) -> Callable[[F], F]:
    """Name the features a kernel needs of its target."""
    return _unchanged


def _unchanged[F](fn: F) -> F:
    return fn


def fused[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Mark a helper whose steps must all join its caller's expression."""
    return fn


class Out:
    """Marks the result operand inside an asm template."""


OUT = Out()
