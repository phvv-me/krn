import contextvars
import sys
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import fields, is_dataclass, replace
from functools import Placeholder, partial, update_wrapper
from inspect import Parameter, Signature
from types import FunctionType, GenericAlias, MethodType, NoneType, UnionType
from typing import TYPE_CHECKING, Literal, TypeGuard, cast, get_args, get_origin, overload

import numpy as np

from .. import receipts, tracing
from .._devices import DeviceLookupError, PlacementError
from .._internals import operation
from .._internals.annotations import annotated, parts, signature
from .._internals.forms import Form, passed_operation
from ..compiler.dtypes import Dtype, as_dtype, is_sketch_type
from ..debug import Explanation
from ..enums import Hold, Match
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
from ..runtime.budget import BoundedMap
from ..runtime.selectors import Bracketed, bracket_refusal
from ..runtime.settings import current_settings, retained
from ..types.method import Method
from ..types.numbers.scalar import Scalar
from .geometry import Blocks, Geometry, Items, Tiles
from .memory import Matrix, Tensor, Tensor3, Vector
from .records import STRUCT_FILE

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ..compiler.source import Location
    from ..runtime.launcher import Bound, Call, Hot, Launcher, Replay
    from ..runtime.settings import Settings


type Keyword = HostArgument | type[Scalar]
type View = tuple[type, tuple[int, ...], tuple[int, ...], str, str, int, int]
type Comparable = Keyword | str | tuple[Kernel, tuple[str, ...], tuple[tuple[str, str], ...]]
type Held = (
    tuple[weakref.ref[Tensor], tuple[View, Device]]
    | tuple[weakref.ref[DataclassInstance], None]
    | tuple[Binding, None]
    | tuple[type, Comparable]
)
type Rest = tuple[tuple[str, ...], Launch | None, Launch | None, Device | None, Device | None, Settings]
type Sizes = int | np.integer | tuple[int | np.integer | Items | Blocks, ...]


class Kernel[**P, R = None]:
    """A function that runs on the device. Capture decides its role from how it is used."""

    __slots__ = (
        "__dict__",
        "_extents",
        "_placed",
        "_routes",
        "_sized",
        "base",
        "binds",
        "fn",
        "key",
        "name",
        "ranks",
        "recents",
    )

    @retained
    def _bracketed(self, selector: Bracketed) -> Placed[P, R]:
        if isinstance(selector, Kernel):
            raise TypeError(
                f"{self.name}: a kernel is not a bracket item; pass `{selector.name}` by its parameter name in the call"
            )
        return self._placed[selector]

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
    def bind(self, *args: P.args, **kwargs: P.kwargs) -> Bound[P]: ...
    @overload
    def bind(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> Bound[P]: ...
    @retained
    def bind(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> Bound[P]:
        return self._placed.bind(*args, launch=launch, **kwargs)

    @overload
    def _launch_resources(
        self, *args: HostArgument, launch: Geometry | None, **kwargs: Keyword
    ) -> tuple[Blocks, int | None]: ...
    @overload
    def _launch_resources[**A](self, *args: A.args, **kwargs: A.kwargs) -> tuple[Blocks, int | None]: ...
    @retained
    def _launch_resources(
        self, *args: HostArgument, launch: Geometry | None, **kwargs: Keyword
    ) -> tuple[Blocks, int | None]:
        return self._placed.launch_resources(args, launch, kwargs)

    @overload
    def explain(self, *args: P.args, **kwargs: P.kwargs) -> Explanation: ...
    @overload
    def explain(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> Explanation: ...
    @overload
    def explain[**A](self, *args: A.args, **kwargs: A.kwargs) -> Explanation: ...
    @retained
    def explain(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> Explanation:
        return self._placed.explain(*args, launch=launch, **kwargs)

    @retained
    def run_on_all_devices(
        self, *args: HostArgument, launch: Geometry | None = None, **kwargs: HostArgument
    ) -> dict[Device, dict[str, np.ndarray]]:
        """Launch on every device at once, one thread per device, each on copies of the NumPy arguments."""
        found = tuple(devices())
        if not found:
            raise DeviceLookupError(
                f"{self.name}: no device krn can launch on is present",
                "Launch on one device, scoped with `with device:`, once a usable device is present",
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

    @overload
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...
    @overload
    def __call__(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> R: ...
    @overload
    def __call__[**A](self, *args: A.args, **kwargs: A.kwargs) -> R: ...
    def __call__[Return](
        self: Kernel[P, Return],
        *args: HostArgument,
        launch: Geometry | None = None,
        **kwargs: Keyword,
    ) -> Return | None:
        """Launch on the device these arguments place it on, evaluating the body's iteration space on them."""
        placed = self._placed
        for hot in placed.hots if receipts.session() is None else ():
            if took := hot.take(args, launch, kwargs):
                if took is Match.SIMILAR:
                    placed.lead(hot)
                return cast("Return", self.handed(args, kwargs)) if self.returns else None
        return self._launch(placed, args, launch, kwargs)

    def __getitem__(self, selector: Items | Blocks | Sizes) -> Placed[P, R]:
        """The kernel with a launch geometry, its tile sizes as ints, or both named.

        `k[64, 32](a, b)` fills the int parameters that have defaults, in their order. A call runs where its tensors
        live, so a device is no bracket item."""
        return self._bracketed(selector)

    def __init__(self, fn: Callable[P, R]) -> None:
        update_wrapper(self, fn, updated=())
        self.fn = fn
        self.name: str = getattr(fn, "__name__", type(fn).__name__)
        self._sized: tuple[str, ...] | None = None
        self.recents: tuple[Recent, ...] = ()
        self.returns: tuple[tuple[int, str], ...] = ()
        self._extents: dict[str, tuple[int | None, ...]] | None = None
        self._placed: Placed[P, R] = Placed(self, None)
        self._routes: dict[Location, Kernel[..., R]] = {}
        self.base: FunctionType | None = None
        self.key: Condition | None = None
        self.binds: dict[str, frozenset[Dtype]] | None = None
        self.ranks: dict[str, int] | None = None

    def handed(self, args: tuple[HostArgument, ...], kwargs: Mapping[str, Keyword]) -> Returned:
        """What a repeated call of a kernel that ends `return out` hands back: each one as passed."""
        if not self.returns:
            return None
        found = tuple(args[at] if at < len(args) else kwargs[name] for at, name in self.returns)
        return cast("Returned", found[0] if len(found) == 1 else found)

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

    def extents(self) -> dict[str, tuple[int | None, ...]]:
        """The dimensions each `Vector`, `Matrix` or `Tensor3` annotation declares, by parameter.

        A literal dimension is its extent, and `int` or a missing dimension is None, which takes any extent. `Tensor`
        declares none: its argument after the element type is the rank. Read on the first use, as `sized` is."""
        if self._extents is None:
            module = sys.modules[self.fn.__module__]
            found: dict[str, tuple[int | None, ...]] = {}
            for name, parameter in signature(self.fn).parameters.items():
                annotation, _ = parts(annotated(parameter.annotation, module))
                if get_origin(annotation) in (Vector, Matrix, Tensor3):
                    found[name] = tuple(_literal_extent(dim) for dim in get_args(annotation)[1:])
            self._extents = found
        return self._extents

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
            node = _Declared(impl)
            node.base, node.key, node.binds, node.ranks = base, key, binds, ranks
            return node

        return register

    def routed(self, body: operation.Body) -> Kernel[..., R]:
        """The kernel that runs a registered body of this kernel, under its name."""
        if body.site not in self._routes:
            kernel = Kernel(operation.specialization_function(body))
            kernel.name = self.name
            self._routes[body.site] = kernel
        return self._routes[body.site]

    def sized(self) -> tuple[str, ...]:
        """The parameters ints in brackets fill, in order: each with an int default that a keyword can name."""
        if self._sized is None:
            self._sized = tuple(
                name
                for name, parameter in signature(self.fn).parameters.items()
                if type(parameter.default) is int and parameter.kind is not Parameter.POSITIONAL_ONLY
            )
        return self._sized


class _Declared[**P, R](Kernel[P, R]):
    """Only a declaration in the class body acts as a descriptor. Stored kernels are values."""

    __slots__ = ()

    @overload
    def __get__(self, instance: None, owner: type | None = None) -> Kernel[P, R]: ...
    @overload
    def __get__(self, instance: DataclassInstance, owner: type | None = None) -> KernelMethod[R]: ...
    def __get__(self, instance: DataclassInstance | None, owner: type | None = None) -> Kernel[P, R] | KernelMethod[R]:
        """A kernel defined in a struct binds the receiver as its first argument, as a method does.

        `Gain(factor=2).apply(x)` passes the struct as `self`; read on the class, it is the kernel itself."""
        if instance is None:
            return self
        return KernelMethod(self, instance)


def _sized_signature(declared: Signature, sizes: Mapping[str, int]) -> Signature:
    """Show bracketed integers as defaults without changing the declaration."""
    if not sizes:
        return declared
    return declared.replace(
        parameters=[
            param.replace(default=sizes[param.name]) if param.name in sizes else param
            for param in declared.parameters.values()
        ]
    )


class KernelMethod[R]:
    """Carry the same receiver through inspection, placement and execution."""

    __slots__ = ("__dict__", "__func__", "__self__", "_call")

    @property
    def __signature__(self) -> Signature:
        return _sized_signature(signature(MethodType(self.fn, self.__self__)), self.sizes)

    @property
    def fn(self) -> Callable[..., R]:
        return self.__func__.fn

    @property
    def name(self) -> str:
        return self.__func__.name

    @property
    def sizes(self) -> dict[str, int]:
        """Bracketed parameters already fixed for this call."""
        return self._call.kept_sizes() if isinstance(self._call, Placed) else {}

    @overload
    def __call__(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> R: ...
    @overload
    def __call__[**A](self, *args: A.args, **kwargs: A.kwargs) -> R: ...
    def __call__(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> R:
        """Launch from the host, or stand for the call inside a kernel, whose arguments are device values."""
        return self._call(self.__self__, *args, launch=launch, **kwargs)

    def __getitem__(self, selector: Items | Blocks | Sizes) -> KernelMethod[R]:
        return KernelMethod(self.__func__, self.__self__, self._call[selector])

    def __init__(
        self, kernel: Kernel[..., R], receiver: DataclassInstance, placed: Placed[..., R] | None = None
    ) -> None:
        update_wrapper(self, kernel.fn, updated=())
        self.__func__ = kernel
        self.__self__ = receiver
        self._call = placed if placed is not None else kernel

    def bind(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> Bound:
        bound = self._call.bind(self.__self__, *args, launch=launch, **kwargs)
        bound.prefix = (self.__self__,)
        return bound

    def explain(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> Explanation:
        return self._call.explain(self.__self__, *args, launch=launch, **kwargs)


def _literal_extent(dim: int | type | GenericAlias) -> int | None:
    """The extent of a dimension written `Literal[n]` or as a bare `n`; `int` and any other dimension is free."""
    value = get_args(dim)[0] if get_origin(dim) is Literal else dim
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _comparable(value: Keyword) -> Comparable:
    """What a call's value is held by, which a later call's value is compared with."""
    if isinstance(value, Kernel | Form | bool | int) or is_sketch_type(value) or _integers_struct(value):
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
    """Whether all leaves are constants, kernel definitions or positional holes."""
    return (
        isinstance(value, partial)
        and isinstance(value.func, Kernel)
        and all(
            item is Placeholder or isinstance(item, bool | int | float | Scalar | Kernel) or numbers_partial(item)
            for item in (*value.args, *value.keywords.values())
        )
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


def _holds_numbers_only(value: DataclassInstance) -> bool:
    """Whether a struct holds numbers alone, so two equal structs pass the same values to a launch."""
    return all(isinstance(getattr(value, field.name), bool | int | float | Scalar) for field in fields(value))


def holds_device_values(value: Keyword) -> TypeGuard[DataclassInstance]:
    """Whether a value is a @struct of device tensors and numbers, with a tensor among them: frozen, the very struct
    passes the same values to every launch, and another struct is another launch."""
    return (
        is_dataclass(value)
        and not isinstance(value, type)
        and hasattr(value, STRUCT_FILE)
        and not _holds_numbers_only(value)
        and all(isinstance(getattr(value, f.name), Tensor | bool | int | float | Scalar) for f in fields(value))
    )


def hold_of(value: Keyword) -> Hold:
    """How a launch kept for the next call holds one argument of the call.

    Every holder of a launch reads an argument here, so the levels cannot disagree about a kind of argument."""
    if isinstance(value, Tensor):
        return Hold.TENSOR
    if isinstance(value, bool | int | float | Scalar | np.generic | Kernel | Form | NoneType):
        return Hold.VALUE
    if isinstance(value, partial):
        return Hold.BOUND if tensors_partial(value) else Hold.VALUE if numbers_partial(value) else Hold.HOST
    if is_dataclass(value) and not isinstance(value, type):
        return Hold.VALUE if _holds_numbers_only(value) else Hold.STRUCT if holds_device_values(value) else Hold.HOST
    return Hold.VALUE if is_sketch_type(value) or passed_operation(value) else Hold.HOST


def view_key(tensor: Tensor) -> View:
    """A tensor's type and view but for its storage."""
    view = tensor.view
    return type(tensor), view.shape, view.byte_strides, view.dtype, view.device, view.byte_offset, view.base_mod_16


RECENTS = 4


class Recent:
    """The launcher of a kernel's last call whose arguments all live on a device or are numbers or number types, with
    what chose it: each tensor held weakly by identity, since a tensor never moves, with its view and device, a struct
    of device tensors weakly by identity alone, each other argument by type and value, and `rest`, the keyword names,
    the geometry, the bracket's geometry and device, the device scope and the settings."""

    __slots__ = ("generation", "held", "launcher", "replay", "rest", "sharing")

    @staticmethod
    def _matched(held: Held, value: Keyword) -> Match | None:
        """How one value matches what holds it, or None.

        An operand left as None matches one held as None alone."""
        if value is None:
            return Match.EXACT if held[0] is NoneType else None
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
            elif hold_of(value) is Hold.VALUE:
                held.append((type(value), _comparable(value)))
            else:
                return None
        return tuple(held)

    def __init__(self, held: tuple[Held, ...], rest: Rest, launcher: Launcher, values: Iterable[Keyword]) -> None:
        self.held, self.rest, self.launcher = held, rest, launcher
        self.sharing = sharing(values)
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
        found = Match.EXACT
        for held, value in zip(self.held, values, strict=True):
            if (each := self._matched(held, value)) is None:
                return None
            if each is Match.SIMILAR:
                found = each
        return found if found is Match.EXACT or self.sharing == sharing(values) else None


def _is_held(held: Held, value: Keyword) -> bool:
    """Whether `value` is the very object `held` holds: the same tensor, or the same number or type. None is the
    operand a call left out, never the reference of a tensor that died or the key of a struct's."""
    holder, key = held
    if value is None:
        return holder is NoneType
    return key is value or (type(holder) is weakref.ref and holder() is value)


def sharing(values: Iterable[Keyword]) -> tuple[int, ...]:
    """Which arguments share bytes: for each tensor among `values`, the first one on its storage.

    The tensors a partial binds count too. Two calls whose tensors have the same views and share storage alike are the
    same launch.
    """
    storages = [
        tensor._storage_id
        for value in values
        for tensor in ((*value.args, *value.keywords.values()) if isinstance(value, partial) else (value,))
        if isinstance(tensor, Tensor)
    ]
    return tuple(storages.index(storage) for storage in storages)


class Placed[**P, R]:
    """A kernel whose launch geometry or tile sizes a bracket names, and the call supplies the rest: `k(x)` runs where
    `x` lives, `k[64, 32](x)` with the sizes 64 and 32."""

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
        launcher = place(arguments, self.device).launcher(self.kernel, blocks, self._types(kwargs))
        if (held := Recent.held_of(values)) is not None:
            self.kernel.recents = (Recent(held, rest, launcher, values), *self.kernel.recents[: RECENTS - 1])
        return launcher

    def lead(self, hot: Hot) -> None:
        """Put first a hot launch that took a call of other tensors, as one made for the call would be.

        A call asks the hot launches in order, and each that refuses costs it microseconds: a bench cell whose
        tensors the fourth one took paid three refusals a call (L1_089 on the Hopper, 21.6 us against 11.8).
        """
        if self.hots[0] is not hot:
            self.hots = (hot, *(other for other in self.hots if other is not hot))

    def _warm(self, recent: Recent, call: Call) -> None:
        """Make the hot launch of a call the kept prepared launch just served.

        The hot launch takes the later calls of the same tensors or of others of their views (`Hot`).
        """
        if (replay := recent.replay) is None or any(replay is cold for cold in self._cold):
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
        kwargs = self._sized(kwargs)
        for hot in self.hots:
            if took := hot.take(args, launch, kwargs):
                if took is Match.SIMILAR:
                    self.lead(hot)
                return cast("Return", self.kernel.handed(args, kwargs))
        return cast("Return", self.run(args, launch, kwargs))

    def run(self, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: Mapping[str, Keyword]) -> Returned:
        """Launch one call, through one of the kernel's last encoded launches when this one matches it."""
        values, rest = (*args, *kwargs.values()), self._rest(launch, kwargs)
        for recent in self.kernel.recents:
            if recent.again(values, rest):
                self._warm(recent, (args, launch, kwargs))
                return self.kernel.handed(args, kwargs)
        launcher = self._launcher(args, launch, kwargs)
        bound = self._values(kwargs)
        if tracing.active():
            with tracing.observe("launch", self.kernel.name, launcher.device.target.arch):
                returned = launcher(*args, **bound)
        else:
            returned = launcher(*args, **bound)
        for recent in self.kernel.recents:
            if recent.launcher is launcher and recent.replay is None and recent.match(values, rest) is not None:
                recent.replay = launcher.replay_of(args, bound, tuple(kwargs))
                break
        return returned

    def __getitem__(self, selector: Bracketed) -> Placed[P, R]:
        """The same kernel with one more thing named: a launch geometry, tile sizes as ints, or both.

        Equal brackets give one object, which keeps the hot launches a repeated call is served from."""
        items = selector if isinstance(selector, tuple) else (selector,)
        if other := [item for item in items if not isinstance(item, Items | Blocks) and not _is_size(item)]:
            raise bracket_refusal(other[0])
        launch = self.launch
        for item in (item for item in items if isinstance(item, Items | Blocks)):
            self._once("launch geometry", launch, item)
            launch = item
        sizes = self._named_sizes(tuple(int(item) for item in items if _is_size(item)), selector)
        if (placed := self._bracketed.get((launch, sizes))) is None:
            placed = Placed[P, R](self.kernel, launch, device=self.device, sizes=sizes)
            placed = self._bracketed.setdefault((launch, sizes), placed)
        return placed

    def _named_sizes(self, sizes: tuple[int, ...], selector: Bracketed) -> tuple[int, ...]:
        """The tile sizes after a bracket: those it names, checked, else those named before."""
        if not sizes:
            return self.sizes
        self._once("tile sizes", self.sizes or None, selector)
        if bad := [size for size in sizes if size < 1]:
            raise ValueError(f"{self.kernel.name}: a tile size is a positive int, not {bad[0]}")
        if len(sizes) > len(sized := self.kernel.sized()):
            raise TypeError(
                f"{self.kernel.name}: brackets name {len(sizes)} tile sizes, and the kernel has {len(sized)} int "
                f"parameters with defaults to take them ({', '.join(sized) or 'none'})"
            )
        return sizes

    @property
    def __signature__(self) -> Signature:
        return _sized_signature(signature(self.kernel.fn), self.kept_sizes() if self.sizes else {})

    def kept_sizes(self) -> dict[str, int]:
        return dict(zip(self.kernel.sized(), self.sizes, strict=False))

    def _sized(self, kwargs: dict[str, Keyword]) -> dict[str, Keyword]:
        """The call's keywords with the bracket's tile sizes added, each under its parameter's name."""
        if not self.sizes:
            return kwargs
        named = self.kept_sizes()
        if twice := named.keys() & kwargs.keys():
            raise TypeError(
                f"{self.kernel.name}: {', '.join(sorted(twice))} is named in the brackets and in the call; name it once"
            )
        return {**kwargs, **named}

    def __init__(
        self, kernel: Kernel[P, R], launch: Launch | None, *, device: Device | None = None, sizes: tuple[int, ...] = ()
    ) -> None:
        update_wrapper(self, kernel.fn, updated=())
        self.kernel, self.launch, self.device, self.sizes = kernel, launch, device, sizes
        self.hots: tuple[Hot, ...] = ()
        self._bracketed: BoundedMap[tuple[Launch | None, tuple[int, ...]], Placed[P, R]] = BoundedMap()
        self._cold: tuple[Replay, ...] = ()

    def _once(self, kind: str, named: Launch | tuple[int, ...] | None, selector: Bracketed) -> None:
        """Refuse a second bracket of one kind, naming both the one already held and the one given."""
        if named is not None:
            raise TypeError(
                f"{self.kernel.name}: a second bracket names {selector!r} where {named!r} is already named; "
                f"keep one {kind}"
            )

    @overload
    def bind(self, *args: P.args, **kwargs: P.kwargs) -> Bound[P]: ...
    @overload
    def bind(self, *args: HostArgument, launch: Launch | None = None, **kwargs: Keyword) -> Bound[P]: ...
    def bind(self, *args: HostArgument, launch: Launch | None = None, **kwargs: Keyword) -> Bound[P]:
        kwargs = self._sized(kwargs)
        bound = self._launcher(args, launch, kwargs).bind(*args, **self._values(kwargs))
        bound.kept.update(self.kept_sizes())
        return bound

    def launch_resources(
        self, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: dict[str, Keyword]
    ) -> tuple[Blocks, int | None]:
        """The grid and the shared bytes the call would launch with, read from the compiled plan."""
        kwargs = self._sized(kwargs)
        return self._launcher(args, launch, kwargs).launch_resources(*args, **self._values(kwargs))

    @overload
    def explain(self, *args: P.args, **kwargs: P.kwargs) -> Explanation: ...
    @overload
    def explain(self, *args: HostArgument, launch: Launch | None = None, **kwargs: Keyword) -> Explanation: ...
    def explain(self, *args: HostArgument, launch: Launch | None = None, **kwargs: Keyword) -> Explanation:
        """The explanation on the device the call would place it on."""
        kwargs = self._sized(kwargs)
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
        kwargs = self._sized(kwargs)
        return self._launcher(args, launch, kwargs).submit(*args, **self._values(kwargs))


def _is_size(item: Bracketed) -> TypeGuard[int | np.integer]:
    """Whether a bracket item is a tile size: a Python or NumPy integer, never a bool."""
    return isinstance(item, int | np.integer) and not isinstance(item, bool | np.bool_)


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
                "Pass the NumPy array, or scope the call to one device with `with device:`",
            )
        case partial():
            raise PlacementError(
                "a partial binds arrays that every device would share, so run_on_all_devices takes no partial",
                "Pass the arrays as the kernel's own arguments, or scope the call to one device with `with device:`",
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


def kernel[**P, R](fn: Callable[P, R]) -> _Declared[P, R]:
    """Declare device code once, including methods on structs."""
    return fn if isinstance(fn, _Declared) else _Declared(fn)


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
