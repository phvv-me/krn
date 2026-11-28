"""Kernel objects, structs, targets, launch geometry and the kernel decorators."""

import contextvars
import sys
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import fields, is_dataclass, replace
from enum import Enum, auto
from functools import partial
from types import FunctionType, GenericAlias, MethodType, UnionType
from typing import TYPE_CHECKING, Literal, cast, get_args, get_origin, overload

import numpy as np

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
from .records import Const, holds_numbers_only

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ..compiler.source import Location
    from ..runtime.launcher import Bound, Call, Hot, Launcher, Replay
    from ..runtime.settings import Settings


# A keyword of a call: an argument by its name, or a number type that binds a type parameter (`A=T.f16`).
type Keyword = HostArgument | type[Scalar]
# a tensor's type and view but for its storage: what a launch encoded for it reads of it
type View = tuple[type, tuple[int, ...], tuple[int, ...], str, str, int]
# what a value other than a tensor is compared by: itself, its text, or a partial's kernel and the text of its numbers
type Comparable = Keyword | str | tuple[Kernel, tuple[str, ...], tuple[tuple[str, str], ...]]
# how `Recent` holds one argument: a tensor weakly with its view and device, any other by its type and value
type Held = tuple[weakref.ref[Tensor], tuple[View, Device]] | tuple[type, Comparable]
# what else chose a launcher: keyword names, geometry, the bracket's device and configuration, scope, settings
type Rest = tuple[
    tuple[str, ...], Launch | None, Launch | None, Device | None, DataclassInstance | None, Device | None, Settings
]


class Kernel[**P, R = None, S = HostArgument, **Q = ...]:
    """A function that runs on the device. Capture decides its role from how it is used.

    A host call infers the geometry from the body: `saxpy(a, x, y)`. Brackets hold one thing: a device, `add_two[d](x)`
    runs on `d`; a launch geometry, `add_two[Items(n)](x)`; or a configuration, `gemm[Tiling(bm=64)](a, b, c)`. The
    keyword `launch=` is the same geometry. A configured kernel, whose first parameter is a `@struct` with `Const`
    fields, uses the defaults of that struct when the call omits it. Each distinct configuration is its own
    specialization, one instance of a generic kernel, and a field may be a type selector
    such as `fp.mmax(16)` that the target resolves. Called from another kernel it is a callee, expanded into the caller.

    P and R describe an entry signature and its result. S and Q describe the configuration and remaining signature
    when a family supplies them. Other configured host calls are validated at runtime.
    """

    __slots__ = ("_extents", "_placed", "_routes", "_shape", "base", "binds", "fn", "key", "name", "ranks", "recent")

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
        # Binding Return through self keeps pyrefly from substituting R's None default in overload consistency checks.
        # A host launcher ignores the return type used when this kernel is captured as a callee.
        if (placed := self._placed.get(None)) is None:
            placed = self._placed[None] = Placed(self, None)
        if (hot := placed.hot) is not None and hot.take(args, launch, kwargs):  # its context already pins the settings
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
        """One device, one launch geometry or one declared configuration per bracket, in either order.

        A bracket is lazy: `k[cfg]` made under one device still runs where its arguments live, because only a device
        bracket names a device. The result type is bound through `self`, as `__call__` binds it. A device bracket is
        made once a device and kept, since a loop names it on every call."""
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
        """Launch on every device at once, one thread per device, each on copies of the NumPy arguments.

        Returns, per device, a host copy of each NumPy parameter the kernel writes, keyed by parameter name (a struct
        field by its dotted name). Each copy has the dtype and shape of the argument it copies, and the caller's arrays
        are not modified, since N devices cannot all write one. A device tensor, a launch whose arrays alias, and a
        kernel that returns an array are refused before any device runs. A device that fails does not stop the others:
        the failures are one ExceptionGroup, each member noted with its device."""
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
                for device in found  # each thread starts in its own copy of this caller's context, scopes included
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
        self.name: str = getattr(fn, "__name__", type(fn).__name__)  # a partial or callable object has no __name__
        self._shape: tuple[int, type[DataclassInstance] | None] | None = None
        self.recent: Recent | None = None  # the launcher of the last call made of device tensors and numbers
        self._extents: dict[str, tuple[int | None, ...]] | None = None
        self._placed: dict[Device | None, Placed[P, R]] = {}  # the device brackets made so far, and the call's (None)
        self._routes: dict[Location, Kernel] = {}  # the routed kernel of each body a target selects
        self.base: FunctionType | None = (
            None  # the function of the root kernel this node descends from; None for a root
        )
        self.key: Condition | None = None  # the condition of this node, its parent's and its own, None for a root
        self.binds: dict[str, frozenset[Dtype]] | None = None  # the dtypes its annotations and its parents' allow
        self.ranks: dict[str, int] | None = None  # the ranks its annotations and its parents' name, by parameter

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
        """A node of this kernel: a body for the targets its condition holds on, and the dtypes its annotations name.

        `@norm.on(Apple)`, `@norm.on(Apple[10])`, `@norm.on(Apple[9] | NV[89])` and a bare `@norm.on` over a body
        annotated `x: Tile[u8]` are nodes of the kernel `norm`, and any node takes `.on` again, so the nodes form a
        graph with the kernel its one root. A node's key is its parent's plus its own condition, and an unannotated
        parameter keeps its parent's dtypes. A call takes the most specific node whose key holds, and the root runs
        where none does. A node called by name runs its own body."""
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
        """The kernel that runs a registered body of this kernel, under its name.

        A body has the kernel's signature, which `_check_kernel_shape` checks at registration, so the routed kernel has
        this type."""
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
        # a bound kernel calls the kernel with the receiver first, which the checker does not follow through MethodType
        return cast("Kernel[..., R, S, Q]", MethodType(self, instance))

    def _refuse_before_launch(
        self, device: Device, launch: Launch | None, args: tuple[HostArgument, ...], kwargs: Mapping[str, HostArgument]
    ) -> None:
        """Refuse, once and in the caller's thread, what every device would refuse.

        A device tensor is refused, and so is a launch whose arrays alias or that returns an array. The bind plans the
        launch on the caller's own arrays, so the alias check sees them before any copy hides them."""
        for argument in (*args, *kwargs.values()):
            _refuse_device_tensors(argument)
        Placed(self, None, device=device).bind(*args, launch=launch, **kwargs).refuse_aliases()

    def _run_copies(
        self, device: Device, launch: Launch | None, args: Iterable[HostArgument], kwargs: Mapping[str, HostArgument]
    ) -> dict[str, np.ndarray]:
        """One device's launch on its own copies of the NumPy arguments, returning the host copies it wrote."""
        current_stream.set(None)  # the context carries the caller's stream, which belongs to the caller's device
        bound = Placed(self, None, device=device).bind(
            *(_copied(argument) for argument in args),
            launch=launch,
            **{name: _copied(argument) for name, argument in kwargs.items()},
        )
        bound.submit()  # a launch with NumPy arguments settles before it returns, so the copies are complete
        return {
            ".".join(path): array
            for name, argument in bound.arguments.items()
            for path, array in _host_arrays((name,), argument)
            if path in bound.ir.written
        }

    def shape(self) -> tuple[int, type[DataclassInstance] | None]:
        """The parameter count, and the configuration struct of the first parameter when it has one.

        A configuration struct is a dataclass with `Const` fields. It is read on the first use: annotations evaluate
        lazily and may name what follows the kernel. A name still undefined stays a `ForwardRef`, which is no
        configuration struct; capture reports it."""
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
    """What a call's value is held by, which a later call's value is compared with.

    It is the value itself for a kernel, a number type, an integer or a struct of integers, which `==` tells apart, and
    its text otherwise, so a float -0.0 is not 0.0 as `==` has it. A partial of a kernel over numbers is its kernel and
    the text of each number it binds, which a partial built afresh for each call matches without the kernel's text."""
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
    """Whether a value is a partial of a kernel that binds Python numbers only.

    A call reads it as its text, so a partial built afresh for each call, as `partial(math.rms, eps=1e-5)`, is the same
    value each time."""
    return (
        isinstance(value, partial)
        and isinstance(value.func, Kernel)
        and all(isinstance(item, bool | int | float | Scalar) for item in (*value.args, *value.keywords.values()))
    )


def view_key(tensor: Tensor) -> View:
    """A tensor's type and view but for its storage.

    Two tensors that one encoded launch serves share it."""
    view = tensor.view
    return type(tensor), view.shape, view.byte_strides, view.dtype, view.device, view.byte_offset


class Match(Enum):
    """How a call matches the kept one: with the same tensors, or with others of the same views."""

    EXACT = auto()
    SIMILAR = auto()


class Recent:
    """The launcher of a kernel's last call whose arguments all live on a device or are numbers or number types, with
    what chose it: each tensor held weakly by identity, since a tensor never moves, with its view and device, each other
    argument by type and value, and `rest`, the keyword names, the geometry, the bracket's device and configuration, the
    device scope and the settings. A call that matches takes the launcher without placing the call again, and once the
    launcher has prepared the call's launch (`replay`), queues it with no second match of the arguments, writing the
    call's tensor addresses into it. A call of other tensors of the same views on the same device, each its own storage
    as the kept call's were (`distinct`), takes it too, which a library call that makes its output afresh each time
    does."""

    __slots__ = ("distinct", "generation", "held", "launcher", "replay", "rest")

    @staticmethod
    def _matched(held: Held, value: Keyword) -> Match | None:
        """How one value matches what holds it, or None.

        It matches as the same tensor or an equal value, or as another tensor of the view on the same device."""
        if not isinstance(tensor := held[0], weakref.ref):  # a loop passes the very object it held, which matches first
            return Match.EXACT if held[1] is value or held == (type(value), _comparable(value)) else None
        if tensor() is value:
            return Match.EXACT
        return Match.SIMILAR if isinstance(value, Tensor) and (view_key(value), value.device) == held[1] else None

    @staticmethod
    def held_of(values: Iterable[Keyword]) -> tuple[Held, ...] | None:
        """How a call's arguments are held: None when a host array or a struct places one, which may copy."""
        held: list[Held] = []
        for value in values:
            if isinstance(value, Tensor):
                held.append((weakref.ref(value), (view_key(value), value.device)))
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
        self.distinct = _distinct(values)
        self.replay: Replay | None = None
        self.generation = (
            operation.generation()
        )  # a registration after this call makes its launcher stale (decision 10)

    def again(self, values: tuple[Keyword, ...], rest: Rest) -> bool:
        """Queue the prepared launch on a call of `values` that matches this one, or return False."""
        if (replay := self.replay) is None or self.match(values, rest) is None:
            return False
        # `order` points only at values the launcher's parameters take, and none takes a type parameter's keyword,
        # the one kind of value that is no host argument, so the filter drops nothing
        operands = tuple([value for value in map(values.__getitem__, replay.order) if not isinstance(value, type)])
        return self.launcher.replay(replay, operands)

    def match(self, values: tuple[Keyword, ...], rest: Rest) -> Match | None:
        """How a call of `values` matches the kept one, or None.

        It matches with the same tensors, or with others of the same views, each its own storage. A loop passes the
        very objects it held, which one pass of identities finds first."""
        if rest != self.rest or len(values) != len(self.held) or self.generation != operation.generation():
            return None
        if all(map(_is_held, self.held, values, strict=True)):  # the lengths are equal, checked above
            return Match.EXACT
        found = [self._matched(held, value) for held, value in zip(self.held, values, strict=True)]
        if None in found:
            return None
        if Match.SIMILAR not in found:
            return Match.EXACT
        return Match.SIMILAR if self.distinct and _distinct(values) else None


def _is_held(held: Held, value: Keyword) -> bool:
    """Whether `value` is the very object `held` holds: the same tensor, or the same number or type."""
    holder, key = held
    return key is value or (type(holder) is weakref.ref and holder() is value)


def _distinct(values: Iterable[Keyword]) -> bool:
    """Whether each tensor among `values` is its own storage."""
    storages = [id(value.allocation) for value in values if isinstance(value, Tensor)]
    return len(set(storages)) == len(storages)


class Placed[**P, R]:
    """A kernel whose device, launch geometry or configuration a bracket names, and the call supplies the rest: `k(x)`
    runs where `x` lives, `k[d](x)` on `d`, `k[cfg](x)` with `cfg`. The brackets chain in either order, and each kind
    is named once: a second device, geometry or configuration raises a TypeError that names both. A configuration the
    call omits is the struct's defaults. A bracketed configuration is an argument like any other: it owns no memory and
    places nothing, and it names no device, so `k[cfg]` made under one device does not select it."""

    @retained
    def _launcher(
        self, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: Mapping[str, Keyword]
    ) -> Launcher:
        """The launcher of one call, on the device its arguments place it on.

        Tiles runs as its blocks, and the configuration the call leaves out is the struct's defaults."""
        rest, recent = self._rest(launch, kwargs), self.kernel.recent
        if recent is not None and recent.match((*args, *kwargs.values()), rest) is not None:
            return recent.launcher
        named = self.launch if launch is None else launch
        blocks = named.blocks if isinstance(named, Tiles) else named
        arguments = (*args, *self._values(kwargs).values())
        configuration = self.configuration if self.configuration is not None else self._default(len(arguments))
        launcher = place(arguments, self.device).launcher(self.kernel, blocks, configuration, self._types(kwargs))
        if (held := Recent.held_of(values := (*args, *kwargs.values()))) is not None:
            self.kernel.recent = Recent(held, rest, launcher, values)
        return launcher

    def _warm(self, recent: Recent, call: Call) -> None:
        """Make the hot launch of a call the kept prepared launch just served, once it is worth making.

        A call of the kept tensors makes it at once. A call of other tensors of the same views makes it when the same
        objects come twice in a row, so a library call that makes its output afresh each time pins nothing. A prepared
        launch the backend cannot pin is not tried again."""
        if (replay := recent.replay) is None or self._cold is replay:
            return
        args, launch, kwargs = call
        values = (*args, *kwargs.values())
        if recent.match(values, self._rest(launch, kwargs)) is not Match.EXACT:
            seen, self._seen = self._seen, tuple(map(id, values))
            if seen != self._seen:
                return
        self.hot = recent.launcher.hot(replay, call)
        self._cold = None if self.hot is not None else replay

    def _rest(self, launch: Launch | None, kwargs: Mapping[str, Keyword]) -> Rest:
        """What chooses a call's launcher besides its values (`Recent`).

        The geometry is the bracket's or `launch=`, never both."""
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
                found[name] = as_dtype(value)  # a type of krn.T, or a dtype
            except TypeError:
                raise TypeError(
                    f"{self.kernel.name}: the type parameter {name} takes a number type such as T.f16, not {value!r}"
                ) from None
        return found

    def _values(self, kwargs: Mapping[str, Keyword]) -> dict[str, HostArgument]:
        """The keywords that bind a parameter of the call.

        A type parameter's keyword is not one of them, and a number type under any other name is refused, since it
        binds nothing."""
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
        taken = (hot := self.hot) is not None and hot.take(args, launch, kwargs)
        # Return is bound through self, as in `Kernel.__call__`. The launcher hands back the arrays as `Returned`;
        # the kernel's own annotation says which of them, and capture has checked the body against it, which the
        # checker cannot see. A call the hot launch takes returns nothing, as a repeat does.
        return cast("Return", None if taken else self.run(args, launch, kwargs))

    def run(self, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: Mapping[str, Keyword]) -> Returned:
        """Launch one call, through the kernel's last encoded launch when this one matches it.

        A repeated launch returns nothing, as the launcher's repeat does; any other call goes through its launcher. A
        repeat makes the hot launch the next identical call takes (`launcher.Hot`), once for each prepared launch."""
        values, rest = (*args, *kwargs.values()), self._rest(launch, kwargs)
        if (recent := self.kernel.recent) is not None and recent.again(values, rest):
            self._warm(recent, (args, launch, kwargs))
            return None
        launcher = self._launcher(args, launch, kwargs)
        bound = self._values(kwargs)
        returned = launcher(*args, **bound)
        recent = self.kernel.recent
        if recent is not None and recent.replay is None and recent.match(values, rest) is Match.EXACT:  # its own memo
            recent.replay = launcher.replay_of(args, bound, tuple(kwargs))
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
        # A host launch discards callee return types and configured-call metadata, as SourceLauncher does.
        self.kernel, self.launch = cast("Kernel[P, R]", kernel), launch
        self.device, self.configuration = device, configuration
        self.hot: Hot | None = None  # the launch an identical call takes (`launcher.Hot`)
        self._cold: Replay | None = None  # the prepared launch that pins nothing, so no hot launch is made again
        self._seen: tuple[int, ...] = ()  # the objects of the last call a similar match served

    def _default(self, count: int) -> DataclassInstance | None:
        """The struct's defaults, when a call of `count` arguments leaves the configuration out.

        A call leaves it out exactly when it passes one argument fewer than the kernel takes."""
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
        """The explanation on the device the call would place it on.

        A refused placement is the explanation's `placement` rows, with no kernel plan."""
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
    """Refuse a device tensor anywhere in a host argument, struct fields included.

    A tensor lives on one device, so it cannot be launched on each of them."""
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
    """The one decorator of device code; capture finds out from the uses whether a function is an entry point, a
    callee, configured or folded. An `async def` kernel awaits its copies and multiplies, which is how a pipeline is
    written (#memory-async).

    Every kernel is a `Kernel`, with its parameters in `P` and its result in `R`: a launch places and calls it, a callee
    returns values to its caller, and `.on` adds its nodes. A generic callee loses, in the checkers, the link between
    its type parameters and its result."""
    return Kernel(fn)


target: Target = Target.of("sm_90a")  # the target of the kernel being captured; a constant in every kernel body


def static_assert(condition: bool, message: str) -> None:
    """Fail the capture with the user's file and line when the condition is false. The condition must be constant."""


def static_warn(condition: bool, message: str) -> None:
    """Warn at capture, once per kernel specialization, when the condition is false."""


def requires[F](*features: Feature) -> Callable[[F], F]:
    """Name the features a kernel needs of its target.

    The decorator changes nothing, so a file imports on any host; capture refuses a target that lacks one, naming the
    targets that have all of them."""
    return _unchanged


def _unchanged[F](fn: F) -> F:
    return fn


def fused[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Mark a helper whose steps must all join its caller's expression. Capture reads the marker from the source and
    refuses the first step that needs its own region (a named binding, a store, a reduction, a transpose or an atomic),
    naming that step. Not exported from `krn` yet: the spelling is proposed."""
    return fn


class Out:
    """Marks the result operand inside an asm template."""


OUT = Out()
