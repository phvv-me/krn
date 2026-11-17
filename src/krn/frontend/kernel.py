"""Kernel objects, structs, targets, launch geometry and the kernel decorators."""

import contextvars
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import fields, is_dataclass, replace
from functools import partial
from types import GenericAlias, MethodType
from typing import TYPE_CHECKING, Literal, cast, get_args, get_origin, overload

import numpy as np

from .._devices import DeviceLookupError, PlacementError
from .._internals.annotations import annotated, evaluated, parts, signature
from ..compiler.dtypes import Dtype, as_dtype
from ..debug import Explanation
from ..facts.targets import Feature, Target
from ..runtime.api import (
    Device,
    Event,
    HostArgument,
    Launch,
    current_stream,
    devices,
    explain_placement,
    place,
)
from ..runtime.selectors import Bracketed, bracket_refusal
from ..runtime.settings import current_settings, retained
from ..types.numbers.scalar import Scalar
from .geometry import Blocks, Geometry, Items, Tiles
from .memory import Matrix, Tensor, Tensor3, Vector
from .records import Const
from .tile import Tile

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ..runtime.launcher import Bound, Launcher


# A keyword of a call: an argument by its name, or a number type that binds a type parameter (`A=T.f16`).
type Keyword = HostArgument | type[Scalar]


class Kernel[**P, R = None, S = HostArgument, **Q = ...]:
    """A function that runs on the device. Capture decides its role from how it is used.

    A host call infers the geometry from the body: `saxpy(a, x, y)`. Brackets hold one thing: a device, `add_two[d](x)`
    runs on `d`; a launch geometry, `add_two[Items(n)](x)`; or a configuration, `gemm[Tiling(bm=64)](a, b, c)`. The
    keyword `launch=` is the same geometry. A configured kernel, whose first parameter is a `@struct` with `Const`
    fields, uses the defaults of that struct when the call omits it. Each distinct configuration is its own
    specialization, one instance of a generic kernel, and a field may be a type selector
    such as `fp.mmax(16)` that the target resolves. Called from another kernel it is a callee, expanded into the caller.

    P and R describe an entry signature and its result. S and Q describe the configuration and remaining signature
    when a family supplies them. Other configured host calls are validated at runtime. Scalar and generator callees keep
    their complete function type through the decorator overload, including generic argument/result relationships.
    """

    __slots__ = ("_extents", "_shape", "fn", "name")

    @overload
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...
    @overload
    def __call__(self, *args: Q.args, **kwargs: Q.kwargs) -> R: ...
    @overload
    def __call__(self, *args: HostArgument, launch: Geometry | None = None, **kwargs: Keyword) -> R: ...
    @retained
    def __call__[Return](
        self: Kernel[P, Return, S, Q],
        *args: HostArgument,
        launch: Geometry | None = None,
        **kwargs: Keyword,
    ) -> Return | None:
        """Launch on the device these arguments place it on, evaluating the body's iteration space on them."""
        # Binding Return through self keeps pyrefly from substituting R's None default in overload consistency checks.
        # A host launcher ignores the return type used when this kernel is captured as a callee. The launch hands back
        # the kernel's result as Returned, which the overloads of this method type as R, so the checker cannot tie them.
        return cast("Return | None", Placed(self, None)(*args, launch=launch, **kwargs))

    @overload
    def __getitem__(self, selector: Device | Items | Blocks) -> Placed[P, R]: ...
    @overload
    def __getitem__(self, selector: DataclassInstance | TileShape) -> Placed[Q, R]: ...
    @retained
    def __getitem__[Return](
        self: Kernel[P, Return, S, Q], selector: Bracketed | TileShape
    ) -> Placed[P, Return] | Placed[Q, Return]:
        """One device, one launch geometry or one declared configuration per bracket, in either order.

        A bracket is lazy: `k[cfg]` made under one device still runs where its arguments live, because only a device
        bracket names a device. The result type is bound through `self`, as `__call__` binds it."""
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
        self._extents: dict[str, tuple[int | None, ...]] | None = None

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

        The geometry is the bracket's or `launch=`, never both, and Tiles runs as its blocks. The configuration the call
        leaves out is the struct's defaults."""
        if launch is not None and self.launch is not None:
            raise TypeError(
                f"{self.kernel.name}: the launch geometry is named twice, in the bracket and as launch=; name it once"
            )
        named = self.launch if launch is None else launch
        blocks = named.blocks if isinstance(named, Tiles) else named
        values = self._values(kwargs)
        arguments = (*args, *values.values())
        configuration = self.configuration if self.configuration is not None else self._default(len(arguments))
        return place(arguments, self.device).launcher(self.kernel, blocks, configuration, self._types(kwargs))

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
        # Return is bound through self, as in `Kernel.__call__`. The launcher hands back the arrays as `Returned`;
        # the kernel's own annotation says which of them, and capture has checked the body against it, which the
        # checker cannot see.
        return cast("Return", self._launcher(args, launch, kwargs)(*args, **self._values(kwargs)))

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


# What a callee hands back to the kernel that calls it: a number, several of them, a tile, or the values it yields.
type _Value = Scalar | int | float | bool | Tile | Iterator
type _Returned = _Value | tuple[_Value, ...]


@overload
def kernel[**P, R: Tensor | tuple[Tensor, ...] | None](fn: Callable[P, R]) -> Kernel[P, R]: ...
@overload
def kernel[F: Callable[..., _Returned]](fn: F) -> F: ...
@overload
def kernel[**P, R](fn: Callable[P, R]) -> Kernel[P, R]: ...
def kernel[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """The one decorator of device code; capture finds out from the uses whether a function is an entry point, a
    callee, configured or folded. An `async def` kernel awaits its copies and multiplies, which is how a pipeline is
    written (#memory-async).

    A function that returns arrays, nothing, or an undeclared result is a `Kernel`, which a launch places and calls.
    A callee that returns values keeps its whole callable type, since splitting a generic signature across a ParamSpec
    and a result type loses the link between its operands and its result in the checkers."""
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
