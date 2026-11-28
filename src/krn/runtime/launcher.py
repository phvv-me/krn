"""A kernel run by a backend on one device: the checks every launch runs, the plan of each argument signature, the
uploads of NumPy arguments, and the launch itself. A device hands back one `Launcher` per kernel, launch and
configuration, and `Bound` is a launch whose arguments are encoded once and replayed.

Every launch runs the checks a device launch runs, here and nowhere else: the device is current, and each tensor
argument is memory the device owns or a verified contract admits. They run before any capture or compile, so a refused
call compiles nothing, and again on every submit of a bound launch.
"""

import inspect
import os
import sys
import threading
import weakref
from collections.abc import Callable, Collection, Generator, Hashable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, is_dataclass, replace
from fractions import Fraction
from hashlib import sha256
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from .._devices.access import require_argument_access
from .._internals import operation
from .._internals.annotations import signature
from .._internals.budget import BoundedMap
from .._internals.floats import float_if_exact
from .._internals.forms import Form
from .._internals.launch import callables, il_path
from .._internals.launch.bulk_views import bulk_tensors, check_bulk_views
from .._internals.launch.callables import admit, operands
from .._internals.launch.capture import capture_kernel, capture_roles, constant_parameters, entry_value
from .._internals.launch.repeat import Repeat, layout_key
from .._internals.launch.staging import Uploads
from ..backends.lanes import value_of
from ..compiler import space
from ..compiler.allocation import OutputPlan
from ..compiler.artifacts import keep_launch, refuse_unadmitted
from ..compiler.depth import passes
from ..compiler.dtypes import F4E2M1X2, Dtype, Kind, denominator_of, is_sketch_type, part_of, to_sketch
from ..compiler.heuristics import contract_row, region_rows, relayout_rows, route_rows, space_text, step_rows
from ..compiler.heuristics import threads as default_threads
from ..compiler.ir import ParamType, SingleBlock, StructType, TensorType, slots
from ..compiler.plan import Plan, plan
from ..compiler.returns import plan_output, refuse_unallocated, refuse_unawaited, refuse_unbound
from ..compiler.touched import note as note_touched
from ..compiler.validity import EmptyMean, empty_mean_extents
from ..debug import Explanation
from ..errors import INFERRED, LaunchOrigin
from ..exceptions.group import origin_at
from ..facts.targets import REDUCTION_WARP
from ..frontend.geometry import Blocks, Items
from ..frontend.kernel import Kernel, Keyword, numbers_partial
from ..frontend.memory import Tensor
from ..frontend.records import holds_numbers_only
from ..layout import assertions_of, check_layouts, layout_of
from ..profile.spans import span
from ..types.numbers.scalar import Scalar
from .api import (
    Device,
    Event,
    HostArgument,
    Launch,
    Returned,
    argument_owners,
    current_device,
    current_generation,
    current_stream,
    holds_host_array,
)
from .arguments import _dtypes, _fold, _layout, tensor_extents
from .cuda_launch import flatten
from .settings import current_settings, snapshot_scope
from .validate import check_aliases, check_extents, refuse_host_fields, stores_as

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from .._internals.il import Kernel as IlKernel
    from ..backends.backend import Backend
    from ..backends.lowered import Lowered
    from ..backends.prepared import Pinned, Prepared
    from ..backends.staged import Staged
    from ..compiler.ir import Kernel as IrKernel
    from ..frontend.geometry import Geometry
    from .api import Stream

RECENT = 4  # the encoded launches a launcher keeps for repeated calls
type Recorder = Callable[[Bound], Event]
_recorder: ContextVar[Recorder | None] = ContextVar("krn_launch_recorder", default=None)


class _Launched(threading.local):
    device: Device | None = None


_launched = _Launched()


def take_launch_device() -> Device | None:
    """The device the calling thread's last launch ran on, cleared on read so a later read sees only a launch made after
    it. None when the thread has launched nothing since it last read."""
    device, _launched.device = _launched.device, None
    return device


def _stride_rows(arguments: Mapping[str, HostArgument]) -> tuple[tuple[str, str, str], ...]:
    """One row per device tensor argument: the byte strides and offset its view is read with, so a transposed or sliced
    view is seen as the view it is, and the layout class the specialization is keyed by. A host array is copied by the
    launch and has no view to report."""
    return tuple(
        (
            "strides",
            f"{name}: byte strides {view.byte_strides}, offset {view.byte_offset}, "
            f"layout {layout_of(argument).describe()}",
            "the launch reads the view in place with these strides",
        )
        for name, argument in arguments.items()
        if isinstance(argument, Tensor) and (view := argument.view)
    )


def _parameter_rows(function: Kernel, ir: IrKernel) -> tuple[tuple[str, str, str], ...]:
    """Each parameter of the captured kernel as a row: its bound type, and whether its annotation declares it or the
    call inferred it from the argument."""
    parameters = signature(function.fn).parameters
    return tuple(
        (
            f"param {name}",
            _spelled(kind),
            "bound by a kernel argument's partial"
            if name not in parameters
            else "inferred from the argument"
            if parameters[name].annotation is inspect.Parameter.empty
            else "declared",
        )
        for name, kind in ir.params
    )


def _spelled(kind: ParamType) -> str:
    """A parameter type as a reader writes it: `f32`, `u32, rank 2` for an array, or the struct's name."""
    match kind:
        case TensorType(dtype=dtype, rank=rank):
            return f"{dtype}, rank {rank}"
        case StructType(name=name):
            return f"struct {name}"
    return str(kind)


@contextmanager
def recording(record: Recorder) -> Generator[None]:
    """While the block runs, each launch on a backend goes to `record` and does not run: a graph records its launches
    this way and replays them later."""
    token = _recorder.set(record)
    try:
        yield
    finally:
        _recorder.reset(token)


type Origin = Callable[[], LaunchOrigin]
type Built = tuple[IrKernel, Lowered, tuple[EmptyMean, ...], tuple[str, ...], operation.Stamp]
_origin: ContextVar[Origin | None] = ContextVar("krn_launch_origin", default=None)
SHAPED = 16  # the layouts a launcher keeps an encoded launch for, newest first
PACKAGE = f"{Path(__file__).resolve().parents[1]}/"  # the frames under the krn package are krn's own


def _caller_origin(kernel: str, target: str, geometry: str) -> Origin:
    """The origin of the user's call that led here: the first frame outside the krn package. Its line is read only when
    a failure needs it, so a launch that succeeds pays for the frame walk alone."""
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(PACKAGE):
        frame = frame.f_back
    if frame is None:
        return lambda: LaunchOrigin(kernel=kernel, target=target, file=None, line=None, geometry=geometry)
    code, offset = frame.f_code, frame.f_lasti
    return lambda: origin_at(code, offset, kernel, target, geometry)


def current_origin() -> Origin | None:
    """The origin of the launch a backend is running, None when it runs outside a launcher."""
    return _origin.get()


@dataclass(frozen=True, slots=True)
class Replay:
    """A prepared launch of one call, the place of each of its operands among a later call's values (the positional
    ones, then the keywords in their order), and the stamp of the operations its plan consulted."""

    prepared: Prepared
    order: tuple[int, ...]
    stamp: operation.Stamp


# a call as `Placed` takes it: its positional arguments, its launch geometry and its keywords
type Call = tuple[tuple[HostArgument, ...], Launch | None, Mapping[str, Keyword]]


class Hot:
    """A call that repeats the very arguments of the call it was made from (`Launcher.hot`), in the context that call
    ran in: the same launch stream, device scope and settings, the same discovery generation and operation tables,
    and no graph recording. Such a call queues the pinned launch (`Prepared.pin`) with no second placement, match or
    encoding; any other call goes the whole way. Tensors are held weakly, as `Recent` holds them, so a hot call keeps
    no tensor alive past its own launch."""

    __slots__ = (
        "_context",
        "_count",
        "_device",
        "_generation",
        "_keys",
        "_launch",
        "_name",
        "_order",
        "_others",
        "_pinned",
        "_stamp",
        "_stream",
        "_tensors",
    )

    def __init__(self, pinned: Pinned, stream: Stream, launcher: Launcher, replay: Replay, call: Call) -> None:
        args, launch, kwargs = call
        values = (*args, *kwargs.values())
        self._pinned, self._stream, self._device, self._name = pinned, stream, launcher.device, launcher.kernel.name
        self._tensors = tuple((at, weakref.ref(value)) for at, value in enumerate(values) if isinstance(value, Tensor))
        self._others = tuple((at, value) for at, value in enumerate(values) if not isinstance(value, Tensor))
        self._count, self._launch, self._keys = len(values), launch, tuple(kwargs)
        # a call of no keywords whose kernel takes its arguments in order, as most calls are, is its own operands
        self._order = None if not kwargs and replay.order == tuple(range(len(args))) else replay.order
        self._context = (current_stream.get(), current_device.get(), current_settings())
        self._generation, self._stamp = launcher.device.generation, replay.stamp

    def _current(self) -> bool:
        """Whether the context is the kept call's and its launch is still current.

        It is stale once a graph records, the devices are discovered again or an operation table changes."""
        stream, scope, settings = self._context
        if (
            current_stream.get() is not stream
            or current_device.get() is not scope
            or current_settings() is not settings
        ):
            return False
        return _recorder.get() is None and current_generation() == self._generation and operation.current(self._stamp)

    def _holds(self, values: Sequence[Keyword]) -> bool:
        """Whether `values` are the kept call's: each tensor the same object, each other value equal.

        The tensors are tested in a loop, and the other values only where there are some, since a generator costs
        more than the tests of a call this short."""
        for at, tensor in self._tensors:
            if tensor() is not values[at]:
                return False
        return not self._others or all((value := values[at]) is held or value == held for at, held in self._others)

    def _repeats(self, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: Mapping[str, Keyword]) -> bool:
        """Whether a call passes the very values of the kept one.

        That is the same keywords and launch geometry, each tensor the same object and each other value equal."""
        values = (*args, *kwargs.values()) if kwargs else args
        if (
            len(values) != self._count
            or ((kwargs or self._keys) and tuple(kwargs) != self._keys)
            or (launch is not self._launch and launch != self._launch)
        ):
            return False
        return self._holds(values)

    def take(self, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: Mapping[str, Keyword]) -> bool:
        """Queue the pinned launch when this call repeats the kept one in its context, else return False."""
        if not self._repeats(args, launch, kwargs) or not self._current():
            return False
        self._device.require_open()
        if self._order is None:
            operands = args
        else:  # the order points only at values the kernel takes, so the filter drops nothing but types them
            values = (*args, *kwargs.values())
            operands = tuple([value for value in map(values.__getitem__, self._order) if not isinstance(value, type)])
        self._stream.admit(self._name, operands)
        _launched.device = self._device
        self._pinned(operands)
        return True


@contextmanager
def launched_from(origin: Origin) -> Generator[None]:
    """While the block runs, a backend's launch reports its failures from `origin`."""
    token = _origin.set(origin)
    try:
        yield
    finally:
        _origin.reset(token)


class Launcher[**P]:
    """A kernel run by a backend on one device. `configuration` is the record the kernel's first parameter takes, which
    every call passes first, so a configured kernel is its launcher with that record fixed. `submit` returns an event
    that resolves once the launch and the copies back into device tensors have run; a launch with a host array waits
    for that event before it returns. A call of a kernel that returns arrays waits for its launch and returns them.
    `snapshot` is the settings the launcher was prepared under, which its plans and launches keep whatever scope a later
    call runs in. `_plans` holds one captured, compiled kernel per snapshot and argument signature."""

    def __init__[R, S, **Q](
        self,
        backend: Backend,
        device: Device,
        kernel: Kernel[P, R, S, Q],
        launch: Launch | None,
        configuration: DataclassInstance | None = None,
        type_arguments: Mapping[str, Dtype] | None = None,
    ) -> None:
        device.require_current()
        self.backend, self.device, self.launch = backend, device, launch
        self.geometry = INFERRED if launch is None else repr(launch)  # as a failure's origin names it
        self.configuration = configuration
        self.type_arguments = dict(type_arguments or {})  # the type parameters the call names by keyword
        self.snapshot = device.settings  # the compiler and semantic settings this launcher was prepared under
        self.kernel = cast("Kernel[P]", kernel)  # capture types its kernel as Kernel; the launch never reads R, S or Q
        self.signature = signature(kernel.fn)
        self._names = tuple(self.signature.parameters)
        self._plain = all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in self.signature.parameters.values())
        # a plan keeps the stamp of the operations its capture consulted, and is rebuilt once one of them has changed
        self._plans: BoundedMap[Hashable, Built] = BoundedMap()
        self._traces: BoundedMap[Hashable, il_path.Trace] = BoundedMap()  # the path each plan was built on
        # the entry ints whose values a capture of each signature folded (W3), which its plans are keyed by
        self._keyed: dict[Hashable, tuple[str, ...]] = {}
        self._buffers: dict[Hashable, Tensor] = {}  # the workspaces of the plans with several launches, by stream
        self._constants = constant_parameters(kernel)
        self._assertions = assertions_of(kernel.fn)
        self._lock = threading.RLock()
        self._recent: tuple[Repeat, ...] = ()  # the last encoded launches, which the same calls submit again
        self._shaped: dict[Hashable, Repeat] = {}  # by `layout_key`, the newest `SHAPED`, for tensors of the same views

    def __call__(self, *args: HostArgument, **kwargs: HostArgument) -> Returned:
        arguments = self.arguments(*args, **kwargs)
        if (last := self._repeated(arguments)) is not None:
            self.restart(last[0].staged, last[1])
            return None
        if (similar := self._similar(arguments)) is not None:
            self.restart(similar[0].staged, similar[1])
            return None
        bound = Bound(self, arguments)
        if not bound.ir.outputs:
            self._dispatch(bound)
            self._remember(arguments, bound)
            return None
        return self._returned(bound)

    def check(self, arguments: Mapping[str, HostArgument]) -> None:
        """The checks every launch runs: the device is current, every tensor argument is memory this device owns or a
        verified contract admits, no argument is a kernel, no struct field is a NumPy array, each `Const` parameter
        takes the kind it declares, each array has the literal extents its annotation declares, and each array has the
        layout its `Annotated` assertions declare. A foreign tensor, a NumPy array in a struct, a wrong kind, extent or
        layout is refused by name before anything is captured or compiled, and a closed device refuses every launch."""
        self.device.require_current()
        self.device.require_open()
        for owner in argument_owners(arguments.values()):
            require_argument_access(self.device, owner)
        constants = self._constants
        for name, argument in arguments.items():
            admit(f"{self.kernel.name}(): `{name}`", argument)
            refuse_host_fields(name, argument, self.device.target.arch)
            if name in constants:
                _fold(self.kernel.name, name, constants[name], argument)
        check_extents(self.kernel.name, self.kernel.extents(), arguments)
        check_layouts(self.kernel.name, self._assertions, arguments)

    def explain(self, *args: HostArgument, **kwargs: HostArgument) -> Explanation:
        """The capture roles, steps, regions, contract, relayouts, backend decisions and geometry of the call on this
        backend, without launching it."""
        arguments = self.arguments(*args, **kwargs)
        ir, lowered = self.plan(arguments)
        trace = self._traces[self._key(arguments)]
        explicit = self.launch is not None
        values = operands(ir, arguments)
        geometry = self._geometry(ir, values)
        found = capture_roles(
            self.kernel,
            tuple(arguments.values()),
            self.device.target,
            self.type_arguments,
            self._keyed_values(self._base(arguments), arguments),
        )
        planned = plan(ir, geometry, self.device.target)
        x, y, z = planned.grid
        threads = x * y * z * planned.threads
        depth = passes(ir, values, threads)
        launch = geometry if lowered.launch is None else _planned_geometry(lowered.launch, _entry_scalars(ir, values))
        return Explanation(
            kernel=ir.name,
            cache=sha256(repr(self._key(arguments)).encode()).hexdigest()[:16],
            target=self.device.target.arch,
            space=tuple(map(space_text, ir.space)),
            geometry={
                "launch": str(launch),
                "inference": "explicit launch" if explicit else "inferred from kernel space",
            },
            decisions=(
                contract_row(ir),
                *relayout_rows(ir),
                *_stride_rows(arguments),
                *route_rows(ir),
                *planned.rows,
                *self.backend.decisions(lowered),
                *trace.decision_rows,
            ),
            variant=f"the {self.backend.name} backend",
            helpers=(),
            roles=tuple((name, tuple(sorted(roles))) for name, roles in found.items()),
            steps=step_rows(ir),
            regions=region_rows(ir),
            signature=_parameter_rows(self.kernel, ir),
            threads=threads,
            passes=depth.count,
            parallelism=depth.rows(threads),
            path=trace.path,
            refusal=trace.reason,
            planned=trace.planned_text,
        )

    def submit(self, *args: HostArgument, **kwargs: HostArgument) -> Event:
        arguments = self.arguments(*args, **kwargs)
        if (last := self._repeated(arguments)) is not None:
            return self.resubmit(last[0].staged, last[1])
        bound = Bound(self, arguments)
        refuse_unawaited(bound.ir)
        event = self._dispatch(bound)
        self._remember(arguments, bound)
        return event

    def restart(self, staged: Staged, values: tuple[HostArgument, ...]) -> None:
        """Queue an encoded launch again with no event of its own, for a call that returns nothing. A failure names this
        call's line, not the line of the call it was encoded for."""
        token = _origin.set(_caller_origin(self.kernel.name, self.device.target.arch, self.geometry))
        try:
            staged.start(self._stream(values), values)
        finally:
            _origin.reset(token)

    def resubmit(self, staged: Staged, values: tuple[HostArgument, ...]) -> Event:
        """Queue an encoded launch again on the launch stream and return its event."""
        return staged.submit(self._stream(values), values)

    def _forget(self, repeat: Repeat) -> None:
        self._recent = tuple(kept for kept in self._recent if kept is not repeat)

    def _remember(self, arguments: Mapping[str, HostArgument], bound: Bound[P]) -> None:
        """Keep the launch `bound` just encoded, so the same call submits it again (`_repeated`).

        The `RECENT` last launches are kept, which covers a loop that alternates a few sets of tensors, such as two
        buffers that swap."""
        if (staged := bound.staged) is None:
            return
        names = tuple(arguments)
        positions = tuple(names.index(name) for name, _ in bound.ir.params)
        repeat = Repeat(staged, tuple(arguments.values()), positions, bound.stamp, self._forget)
        self._recent = (repeat, *self._recent[: RECENT - 1])
        if (key := layout_key(tuple(arguments.values()))) is not None:
            self._shaped.pop(key, None)
            self._shaped[key] = repeat
            if len(self._shaped) > SHAPED:
                del self._shaped[next(iter(self._shaped))]

    def _repeated(self, arguments: Mapping[str, HostArgument]) -> tuple[Repeat, tuple[HostArgument, ...]] | None:
        """A recent encoded launch and the values it takes, for a call of the arguments it was encoded from.

        A graph that records its launches takes each as a bound launch, so nothing is repeated while one records."""
        if not (recent := self._recent) or _recorder.get() is not None:
            return None
        given = tuple(arguments.values())
        for repeat in recent:
            if (values := repeat.operands(given)) is not None:
                return repeat, values
        return None

    def _similar(self, arguments: Mapping[str, HostArgument]) -> tuple[Repeat, tuple[HostArgument, ...]] | None:
        """An encoded launch of earlier tensors of the same layouts, encoded again for these, and the values it takes.

        Tensors of one dtype, shape, strides and device pass every check the first launch ran but two: the device each
        lives on, checked here, and the storage two may share, which `layout_key` leaves to the full launch."""
        if _recorder.get() is not None or (key := layout_key(tuple(arguments.values()))) is None:
            return None
        if key not in self._shaped or not operation.current((kept := self._shaped[key]).stamp):
            return None
        for owner in argument_owners(arguments.values()):
            require_argument_access(self.device, owner)
        given = tuple(arguments.values())
        values = tuple(given[position] for position in kept.positions)
        return Repeat(kept.staged.rebound(values), (), kept.positions, kept.stamp, self._forget), values

    def replay_of(
        self, args: tuple[HostArgument, ...], kwargs: Mapping[str, HostArgument], names: tuple[str, ...]
    ) -> Replay | None:
        """The prepared launch of the call of `args` and `kwargs`, which `replay` queues for later calls.

        None when the call repeats no encoded launch, of its own tensors or of earlier ones of the same layouts, when
        this launcher passes a configuration, when the call leaves a value it takes to its default, or when the backend
        cannot prepare the launch."""
        arguments = self.arguments(*args, **kwargs)
        # a call `_similar` served is no recent repeat: with no prepared launch, every later call was placed again
        if self.configuration is not None or (found := self._repeated(arguments) or self._similar(arguments)) is None:
            return None
        repeat = found[0]
        called = {name: place for place, name in enumerate((*self._names[: len(args)], *names))}
        order = tuple(called.get(self._names[position], -1) for position in repeat.positions)
        if -1 in order or (prepared := repeat.staged.prepare()) is None:
            return None
        return Replay(prepared=prepared, order=order, stamp=repeat.stamp)

    def replay(self, replay: Replay, operands: tuple[HostArgument, ...]) -> bool:
        """Queue `replay` on `operands`, taken by its `order` from a call that matched its own.

        It returns False while a graph records, or after an operation its plan consulted has changed. The call's
        tensors have the views and the device of the prepared call's, so every check of the arguments still holds."""
        if _recorder.get() is not None or not operation.current(replay.stamp):
            return False
        if not replay.prepared.fails:  # only a failure reads the origin, so its frame walk is spared
            replay.prepared.start(self._stream(operands), operands)
            return True
        token = _origin.set(_caller_origin(self.kernel.name, self.device.target.arch, self.geometry))
        try:
            replay.prepared.start(self._stream(operands), operands)
        finally:
            _origin.reset(token)
        return True

    def hot(self, replay: Replay, call: Call) -> Hot | None:
        """The hot launch of a call `replay` serves: its prepared launch pinned to the call's own tensors.

        None while a graph records, for a launch that can fail (each start takes a fresh error buffer) and where the
        backend pins nothing."""
        args, _, kwargs = call
        values = (*args, *kwargs.values())
        operands = tuple([value for value in map(values.__getitem__, replay.order) if not isinstance(value, type)])
        if replay.prepared.fails or _recorder.get() is not None:
            return None
        stream = self._stream(operands)
        if (pinned := replay.prepared.pin(stream, operands)) is None:
            return None
        return Hot(pinned, stream, self, replay, call)

    def _stream(self, values: tuple[HostArgument, ...]) -> Stream:
        """The launch stream, ready for an encoded launch of `values`.

        Every check that reads the arguments passed when the launch was encoded, and a tensor never changes what they
        read, so only the device and the stream are checked here."""
        self.device.require_current()
        self.device.require_open()
        _launched.device = self.device
        stream = self.device.launch_stream()
        stream.admit(self.kernel.name, values)
        return stream

    def bind(self, *args: HostArgument, **kwargs: HostArgument) -> Bound[P]:
        bound = self._bound(*args, **kwargs)
        refuse_unbound(bound.ir)
        return bound

    def _bound(self, *args: HostArgument, **kwargs: HostArgument) -> Bound[P]:
        return Bound(self, self.arguments(*args, **kwargs))

    def _dispatch(self, bound: Bound[P]) -> Event:
        """Record the launch into the graph that is being recorded, else submit it."""
        if (record := _recorder.get()) is not None:
            return record(bound)
        return bound.submit(planned=True)

    def _returned(self, bound: Bound[P]) -> Tensor | tuple[Tensor, ...]:
        """Launch a kernel that returns arrays and wait for it, so the arrays are complete when they are handed back. A
        graph that records the call cannot wait, and a pool worker would wait on the lane that its own thread drains."""
        name = bound.ir.outputs[0].name
        if _recorder.get() is not None:
            raise RuntimeError(
                f"`{name}` is a returned array, which cannot be awaited while a graph records it; call the kernel "
                "outside the graph, or record only launches that return nothing"
            )
        if self.device.on_worker():
            raise RuntimeError(
                f"`{name}` is a returned array, and a call that returns an array waits for its launch, which a pool "
                "worker cannot do: the lane it waits on is drained by this very thread; call it from the host thread"
            )
        event, outputs = self.run(bound.ir, bound.lowered, bound.arguments, planned=True)
        event.wait()
        return outputs[0] if len(outputs) == 1 else outputs

    def arguments(self, *args: HostArgument, **kwargs: HostArgument) -> dict[str, HostArgument]:
        """The call's arguments by parameter name, with the defaults filled in and the configuration first when this
        launcher has one. A call that does not bind is refused under the kernel's name, as a Python call is."""
        leading: tuple[HostArgument, ...] = () if self.configuration is None else (self.configuration,)
        values = (*leading, *args)
        if self._plain and not kwargs and len(values) == len(self._names):  # every parameter takes one positional value
            return dict(zip(self._names, values, strict=True))
        rest = self._names[len(values) :]
        if self._plain and len(kwargs) == len(rest) and all(name in kwargs for name in rest):
            # every parameter is given once, by position or by its own name, so nothing binds or defaults
            return {**dict(zip(self._names, values, strict=False)), **{name: kwargs[name] for name in rest}}
        try:
            bound = self.signature.bind(*leading, *args, **kwargs)
        except TypeError as error:
            raise TypeError(f"{self.kernel.name}(): {error}") from error
        bound.apply_defaults()
        return dict(bound.arguments)

    def plan(self, arguments: Mapping[str, HostArgument]) -> tuple[IrKernel, Lowered]:
        """Capture, admit, lower and compile the kernel for these arguments once per signature.

        The capture runs on the device's target. The checks, the empty-mean check that reads the values, and the
        bulk-copy views run on every call."""
        found = self.planned(arguments)
        return found[0], found[1]

    def planned(self, arguments: Mapping[str, HostArgument]) -> Built:
        """The plan of `plan`, with the stamp of the operations its capture consulted."""
        self.check(arguments)
        base = self._base(arguments)
        key = self._key(arguments)
        with self._lock:
            if key not in self._plans or not operation.current(self._plans[key][4]):
                with operation.recording() as consulted:
                    ir, lowered, trace, keyed = self._build(arguments, self._keyed_values(base, arguments))
                stamp = operation.stamp_of(consulted)
                self._keyed[base] = tuple(name for name, _ in keyed)
                key = self._key(arguments)  # now with the values this capture folded
                self._plans[key] = (ir, lowered, empty_mean_extents(ir), bulk_tensors(ir), stamp)
                self._traces[key] = trace
            found = self._plans[key]
        note_touched(found[0])  # the shared point of a launch: a cache hit touches what its cold capture touched
        if found[2]:  # a kernel with no reduction over an axis that can be empty reads no values here
            space.check_empty_means(found[0], found[2], tuple(operands(found[0], arguments).values()))
        check_bulk_views(found[3], arguments)
        _refuse_adopted(found[0], arguments)
        return found

    def adopt(self, ir: IrKernel, arguments: Mapping[str, HostArgument]) -> dict[str, HostArgument]:
        """The arguments with each Python number on a scalar parameter converted to that parameter's type by the
        kernel-literal rule, so `2.0` on an f32 parameter is an f32 and `300` on a u8 parameter raises OverflowError
        naming it. Typed values and arrays pass as they are."""
        declared = dict(ir.params)
        return {name: _adopted(self.kernel.name, name, declared.get(name), value) for name, value in arguments.items()}

    def _key(self, arguments: Mapping[str, HostArgument]) -> Hashable:
        """The specialization key of a call: its signature (`_base`) and the value of each entry int that an earlier
        capture of that signature folded, so a plan built for n=1024 serves n=2048 only where n was not folded."""
        base = self._base(arguments)
        return base, tuple(self._keyed_values(base, arguments).items())

    def _sizes(self, arguments: Mapping[str, HostArgument]) -> tuple[Hashable, ...]:
        """The size class and chunk count of each extent of each array argument (SPEC ruling 11), never the extent: the
        IL path plans a long row as chunks, so a plan serves another size only in the same class. The block's threads
        are the launch's when it names them, else each width a block takes by default, so a plan is shared only where
        the classes agree for all of them; the rows are the other axes of the array."""
        threads = (
            (self.launch.threads,) if isinstance(self.launch, Blocks) and self.launch.threads else (128, 256, 1024)
        )
        return tuple(
            (name, width, il_path.size_classes(self.device.target, shape, prod(shape[:-1]), width))
            for name, value in arguments.items()
            if isinstance(value, np.ndarray | Tensor)
            for shape in [tuple(value.shape)]
            for width in threads
        )

    def _keyed_values(self, base: Hashable, arguments: Mapping[str, HostArgument]) -> dict[str, int]:
        """The entry ints that captures of the signature `base` folded, with the values this call gives them."""
        values = tuple(arguments.values())
        found = {name: entry_value(self.kernel, values, name) for name in self._keyed.get(base, ())}
        return {name: value for name, value in found.items() if value is not None}

    def _base(self, arguments: Mapping[str, HostArgument]) -> Hashable:
        """The signature of a call: the settings it was prepared under, the launch, and what compiling depends on in
        each argument. `PYTHONBREAKPOINT` is read at capture, where `0` drops a breakpoint, so it is keyed too."""
        constants = self._constants
        return (
            self.snapshot.key,
            il_path.signature(),  # the pieces of the IL path a plan was built with
            os.environ.get("PYTHONBREAKPOINT"),
            repr(self.launch),
            self._sizes(arguments),
            repr(sorted(self.type_arguments.items())),
            *(
                callables.key(name, value)
                if callables.is_callable(value)
                else _signature(value, name in constants, constants.get(name))
                for name, value in arguments.items()
            ),
        )

    def run(
        self, ir: IrKernel, lowered: Lowered, arguments: Mapping[str, HostArgument], *, planned: bool = False
    ) -> tuple[Event, tuple[Tensor, ...]]:
        """Launch the compiled kernel of `lowered` on the arguments as they are now, after the checks. Each array the
        kernel returns is allocated for this launch and passed after the declared arguments, so the launch fills it. A
        zero-element array runs no kernel. Each NumPy array is read through an upload on the launch stream, and the
        arrays the kernel writes are copied back once the launch has run. A launch with a NumPy array among its
        arguments settles before it returns, so its failures raise at the call; a launch on device tensors alone
        delivers them at a settle point. Returns the completion event and the arrays the kernel returns. `planned` says
        the caller just ran `plan` on these arguments, so the checks it ran stand and are not repeated."""
        event, outputs, _ = self._run(ir, lowered, arguments, planned=planned)
        return event, outputs

    def staged(
        self, ir: IrKernel, lowered: Lowered, arguments: Mapping[str, HostArgument], *, planned: bool = False
    ) -> tuple[Event, Staged | None]:
        """`run` for a launch that may be submitted again: its event and the encoded launch.

        The encoded launch is None for a kernel that returns arrays, which each launch allocates, for an argument a
        later launch may read differently (a NumPy array, a struct, a kernel), and for a launch the backend encodes
        anew each time. Otherwise `resubmit` and `restart` queue it again."""
        event, _, staged = self._run(ir, lowered, arguments, planned=planned)
        return event, staged

    def _run(
        self, ir: IrKernel, lowered: Lowered, arguments: Mapping[str, HostArgument], *, planned: bool
    ) -> tuple[Event, tuple[Tensor, ...], Staged | None]:
        """The launch of `run`: its event, the arrays the kernel returns, and the encoded launch of `staged`."""
        if not planned:
            self.check(arguments)
        _launched.device = self.device
        plans = [plan_output(handle, arguments, target=self.device.target.arch) for handle in ir.outputs]
        with span(f"allocate {ir.name} outputs") if plans else nullcontext():
            outputs = {plan.name: self._allocate(plan) for plan in plans}
        values = operands(ir, arguments)
        stream = self.device.launch_stream()
        # the lane holds the tensors until the launch completes
        stream.keep_launch(ir.name, (*values.values(), *outputs.values()))
        if plans and all(plan.zero_work for plan in plans):
            return stream.record(), tuple(outputs.values()), None
        event, staged = self._started(ir, lowered, arguments, values, outputs)
        return event, tuple(outputs.values()), staged

    def _started(
        self,
        ir: IrKernel,
        lowered: Lowered,
        arguments: Mapping[str, HostArgument],
        values: Mapping[str, HostArgument],
        outputs: Mapping[str, Tensor],
    ) -> tuple[Event, Staged | None]:
        """Upload the host arrays, launch the kernel and settle the copies back.

        The launch runs on the operands `values` and the returned arrays `outputs`. It is kept encoded when nothing
        is returned and every argument is a device tensor or a number."""
        geometry = self._geometry(ir, values)
        self._admit(ir, geometry, values)
        uploads = Uploads(self.device, {**values, **outputs}, ir)
        fixed = not outputs and all(map(_read_the_same, arguments.values()))
        passed = tuple(uploads.arguments.values())
        launched, staged = self._launch(lowered, passed, self.device.launch_stream(), geometry, fixed=fixed)
        event = uploads.settle(launched)
        if any(holds_host_array(argument) for argument in arguments.values()):
            event.wait()
        return event, staged

    def _admit(self, ir: IrKernel, geometry: Geometry, values: Mapping[str, HostArgument]) -> None:
        """Refuse, before the upload, a grid the device cannot launch and a whole-tensor reduction it cannot run.

        The grid and the threads are the plan the backends launch, read from the same geometry."""
        with snapshot_scope(self.snapshot):
            planned = plan(ir, geometry, self.device.target)
        self.device.require_grid(ir.name, planned.grid)
        self._refuse_single_block(ir, planned, values)

    def _refuse_single_block(self, ir: IrKernel, planned: Plan, values: Mapping[str, HostArgument]) -> None:
        """Refuse a whole-tensor reduction this launch runs in more than one block, and one with no value.

        A max or min over no elements has no value."""
        if (record := ir.single_block) is None:
            return
        grid = planned.grid
        if grid[0] * grid[1] * grid[2] > 1:
            raise space.SingleBlockError(ir, grid[0] * grid[1] * grid[2])
        self._refuse_lanes(ir, record, planned.threads)
        if record.reduction in ("max", "min") and space.evaluate(record.size, values) == 0:
            raise ValueError(
                f"{ir.name}: `{record.reduction}()` over a whole tensor with no elements has no value; reduce a tensor "
                "with at least one element, or check its size on the host first"
            )

    def _refuse_lanes(self, ir: IrKernel, record: SingleBlock, threads: int) -> None:
        """Refuse a canonical whole-tensor reduction launched with lanes it cannot fold or stage."""
        if record.canonical and (threads < REDUCTION_WARP or threads % REDUCTION_WARP):
            raise ValueError(
                f"{ir.name}: the canonical `{record.reduction}()` folds a whole warp of lanes, and this launch has "
                f"{threads} threads on {self.device.target.arch}; launch a multiple of {REDUCTION_WARP} threads, "
                f"such as `Blocks(1, threads={REDUCTION_WARP})`"
            )
        if record.staged and threads > record.staged:
            raise ValueError(
                f"{ir.name}: the canonical `{record.reduction}()` stages one value per thread on "
                f"{self.device.target.arch}, which holds {record.staged} threads, and this launch has {threads}; "
                f"launch at most {record.staged} threads"
            )

    def _allocate(self, plan: OutputPlan) -> Tensor:
        """The array a launch returns: uninitialized memory, or the array `full` fills before the launch."""
        dtype = to_sketch(plan.allocation.dtype)
        if plan.fill is None:
            return self.device._empty(dtype, *plan.allocation.shape)
        return self.device._full(dtype, plan.allocation.shape, plan.fill)

    def _geometry(self, ir: IrKernel, values: Mapping[str, HostArgument]) -> Geometry:
        """The launch of one call: the geometry the caller names, else one thread per element of the longest SIMT
        returned array, else the geometry the body's loops and tiles give. `values` are the kernel's operands."""
        if self.launch is not None:
            space.refuse_unused_axes(ir, self.launch)
            return self.launch
        if simt := [handle for handle in ir.outputs if handle.simt]:
            return Items(max(space.evaluate(handle.shape[0], values) for handle in simt))
        return space.geometry(ir, tuple(values.values()), default_threads(ir, current_settings()))

    def _build(
        self, arguments: Mapping[str, HostArgument], keyed: Mapping[str, int]
    ) -> tuple[IrKernel, Lowered, il_path.Trace, tuple[tuple[str, int], ...]]:
        """Capture, admit, lower and compile the kernel, with the entry ints `keyed` folded at capture. The lowering
        takes the IL path (bridge, passes, legalization, the backend's printer) and falls back to today's printer where
        a piece refuses the kernel by name; the trace says which path ran. The last item is every entry int the capture
        folded, which the plan is keyed by."""
        values = tuple(arguments.values())
        target = self.device.target
        refuse_unadmitted(self.backend, target)
        with snapshot_scope(self.snapshot):  # capture, admission and compilation read this launcher's settings
            captured = capture_kernel(self.kernel, values, target, self.type_arguments, keyed)
            ir = captured.kernel
            found = _dtypes(tuple(self.signature.parameters), values, target.arch)
            hosted = {name for name, value in arguments.items() if isinstance(value, np.ndarray)}
            _refuse_dtype_mismatch(self.kernel.name, ir, found, hosted)
            if not self.backend.allocates_returns:
                refuse_unallocated(ir, target.arch)
            geometry = self._geometry(ir, operands(ir, arguments))
            threads = plan(ir, geometry, target).threads
            self.device.require_block_threads(self.kernel.name, threads)
            self.backend.admit(ir, target, geometry)
            pins = frozenset(name for name, kind in self._constants.items() if kind is not type)
            numbers = {name: v for name in pins if isinstance(v := arguments[name], int | float)}
            folded = {**dict(captured.keyed), **numbers}
            extents = _entry_scalars(ir, operands(ir, arguments))
            lowered, trace = il_path.lowered(ir, self.backend, target, geometry, threads, folded, pins, extents)
            for each in [phase.lowered for phase in lowered.phases] or [lowered]:
                keep_launch(self.backend, each)  # before the compile, so a refusal repeats on every launch
            # the lowering's kernel is the launch's: the entry signature the IL path kept, else the capture's own
            return lowered.kernel, self._compiled(lowered), trace, captured.keyed

    def _compiled(self, lowered: Lowered) -> Lowered:
        """`lowered` compiled by the backend. A plan of several launches compiles each of its phases, and not itself:
        its own kernel is the declared signature, which no phase takes."""
        if not lowered.phases:
            return self.backend.compile(lowered)
        compiled = (replace(phase, lowered=self.backend.compile(phase.lowered)) for phase in lowered.phases)
        return replace(lowered, phases=tuple(compiled))

    def _workspace(self, stream: Stream, lowered: Lowered, name: str, dtype: Dtype, count: int) -> Tensor:
        """The device buffer of the workspace `name` of this plan on `stream`, kept across calls at the largest count
        asked. A call writes its partials before it reads them and a stream runs its launches in order, so a call may
        reuse what the last one left; a larger count takes a new buffer, and the launch in flight holds the old one."""
        key = (id(stream), lowered.key, name)
        with self._lock:
            held = self._buffers.get(key)
            if held is None or held.shape[0] < count:
                held = self._buffers[key] = self.device._empty(to_sketch(dtype), count)
        return held

    def _launch_phases(self, lowered: Lowered, values: tuple[HostArgument, ...], stream: Stream) -> Event:
        """Launch the phases of a plan in order on one stream. Each workspace is one device buffer however many phases
        share it, allocated at the largest count any phase asks for, and each phase takes the grid and block its IL
        kernel evaluates to for these arguments, then the workspaces it names after the declared arguments."""
        scalars = _entry_values(lowered, values)
        buffers = {
            name: self._workspace(stream, lowered, name, dtype, count)
            for name, (dtype, count) in il_path.workspace_sizes(lowered.phases, scalars).items()
        }
        events = []
        for phase in lowered.phases:
            workspaces = tuple(buffers[il_path.buffer_name(workspace)] for workspace in phase.il.workspaces)
            geometry = _planned_geometry(phase.il, scalars)
            events.append(self.backend.launch(phase.lowered, (*values, *workspaces), geometry, stream))
        return events[-1]

    def _launch(
        self,
        lowered: Lowered,
        values: tuple[HostArgument, ...],
        stream: Stream,
        geometry: Geometry,
        *,
        fixed: bool,
    ) -> tuple[Event, Staged | None]:
        """Launch on the backend.

        A launch of `fixed` values (device tensors and numbers, nothing returned) is encoded once where the backend
        can keep it, submitted, and handed back for the next submit."""
        name = lowered.kernel.name
        origin = _caller_origin(name, self.device.target.arch, self.geometry)
        with snapshot_scope(self.snapshot), launched_from(origin):
            if lowered.phases:  # several launches share workspaces, which a launch encoded once cannot allocate anew
                return self._launch_phases(lowered, values, stream), None
            if lowered.launch is not None:  # the plan's own grid: a rows loop on the grid has a block a row
                geometry = _planned_geometry(lowered.launch, _entry_values(lowered, values))
            staged = self.backend.stage(lowered, values, geometry, stream) if fixed else None
            if staged is None:
                return self.backend.launch(lowered, values, geometry, stream), None
            stream.admit(name, values)  # refused before enqueue once the stream is quarantined
            return staged.submit(stream, values), staged


class Bound[**P]:
    """A launch whose arguments are already encoded: the kernel is captured, admitted and compiled once for them. Its
    first submit runs every check and stages the arguments, and where the backend can keep that launch encoded
    (`staged`), each later submit is one dispatch that re-reads nothing. Any other launch stages its arguments on
    every submit, as they are then."""

    def __init__(self, launcher: Launcher[P], arguments: dict[str, HostArgument]) -> None:
        self.launcher = launcher
        self._prepare(arguments)

    def __call__(self) -> None:
        if (staged := self.staged) is not None:
            self.launcher.restart(staged, self._operands)
        else:
            self.submit()

    def refuse_aliases(self) -> None:
        """Refuse two arrays of this launch whose bytes overlap when one is written.

        One device's launch refuses them the same way, before anything is copied."""
        check_aliases(tensor_extents(self.ir, tuple(operands(self.ir, self.arguments).values())))

    def submit(self, *, planned: bool = False) -> Event:
        """Launch the bound arguments. A launch that is not kept encoded re-runs the checks, since what it passes may
        have changed since `bind`, unless `planned` says the caller planned these arguments in the same call."""
        if (staged := self.staged) is not None:
            return self.launcher.resubmit(staged, self._operands)
        event, self.staged = self.launcher.staged(self.ir, self.lowered, self.arguments, planned=planned)
        return event

    def rebind(self, *args: HostArgument, **kwargs: HostArgument) -> None:
        """Overwrite the encoded pointers and scalars for the next batch, planning the launch again for them."""
        self._prepare(self.launcher.arguments(*args, **kwargs))

    def _prepare(self, arguments: dict[str, HostArgument]) -> None:
        """Plan the launch for these arguments, then hold them as the kernel's parameters take them."""
        self.ir, self.lowered, *_, self.stamp = self.launcher.planned(arguments)
        self.arguments = self.launcher.adopt(self.ir, arguments)
        self.staged: Staged | None = None  # the encoded launch, kept by the first submit when the backend can keep one
        self._operands = tuple(operands(self.ir, self.arguments).values())


def _adopted(kernel: str, name: str, declared: ParamType | None, value: HostArgument) -> HostArgument:
    """A Python number passed to a scalar parameter, as that parameter's type, and a `Fraction` passed to a rational
    one, checked part by part. Typed values, arrays and parameters that are not scalars (a Const parameter folds into
    the body and has no entry) pass unchanged."""
    if isinstance(declared, Dtype) and isinstance(value, bool | int | float) and not isinstance(value, np.generic):
        return declared.literal(value, f"`{name}` of {kernel}()")
    if isinstance(declared, Dtype) and declared.is_rational and isinstance(value, Fraction):
        num, den = value.as_integer_ratio()  # each part must fit its integer type
        part_of(declared).literal(num, f"`{name}` of {kernel}()")
        denominator_of(declared).literal(den, f"`{name}` of {kernel}()")
    return value


def _refuse_adopted(kernel: IrKernel, arguments: Mapping[str, HostArgument]) -> None:
    """Refuse a Python number that a parameter adopts at a use when it does not fit that type: the OverflowError names
    the parameter and the type before the launch, as a literal that does not fit does at capture."""
    for name, dtype in kernel.adopted:
        value = arguments.get(name)
        if isinstance(value, bool | int | float) and not isinstance(value, np.generic):
            dtype.literal(value, f"`{name}` of {kernel.name}()")


def _refuse_dtype_mismatch(kernel: str, ir: IrKernel, dtypes: Mapping[str, Dtype], hosted: Collection[str]) -> None:
    """Refuse a tensor argument whose element type differs from the one its parameter declares, naming both and the fix.
    A parameter typed by a type variable takes its argument's type, so only a declared element type can differ. A packed
    word takes the 32-bit unsigned array it is stored as, and a packed float4 takes a host array (`hosted`), which the
    launch packs; the rank is checked by the backend that launches it."""
    for name, declared in ir.params:
        actual = dtypes.get(name)
        if (
            isinstance(declared, TensorType)
            and actual is not None
            and not stores_as(declared.dtype, actual, name in hosted)
        ):
            raise TypeError(
                f"{kernel}(): `{name}` is declared {declared.dtype} and its argument is {actual}"
                f"{_ml_dtypes_note(declared.dtype, actual)}: convert the argument to {declared.dtype}, "
                f"or declare `{name}` as {actual}"
            )


def _ml_dtypes_note(declared: Dtype, actual: Dtype) -> str:
    """The hint for a bf16 or fp8 host array, which numpy holds only through ml_dtypes, and for a packed float4 declared
    where a device tensor is passed; empty when neither applies."""
    if declared == F4E2M1X2:
        return " (a packed f4e2m1x2 parameter takes a host float4_e2m1fn array, which the launch packs)"
    named = [
        dtype
        for dtype in (declared, actual)
        if dtype.kind is Kind.FLOAT and (dtype.bits == 8 or (dtype.bits, dtype.man) == (16, 7))
    ]
    return f" (a host {named[0]} array needs ml_dtypes)" if named else ""


def _read_the_same(value: HostArgument) -> bool:
    """Whether a later launch of `value` reads it as this one did, so the launch can be kept encoded: a device tensor,
    a number, a number type, a kernel the specialization compiled in, a partial of one that binds numbers, or a struct
    of numbers."""
    if is_dataclass(value) and not isinstance(value, type):
        return holds_numbers_only(value)
    return (
        isinstance(value, Tensor | Scalar | np.generic | int | float | Kernel | Form)
        or is_sketch_type(value)
        or numbers_partial(value)
    )


def _entry_scalars(ir: IrKernel, operands_: Mapping[str, HostArgument]) -> dict[str, int | float]:
    """The entry scalars of a call and the extents of its arrays, by the names the IL entry signature gives them: a
    number by its parameter name and an array's axis as `x_n0`, from which the IL evaluates the launch."""
    found: dict[str, int | float] = {}
    for name, kind in ir.params:
        argument = operands_[name]
        if isinstance(kind, TensorType) and isinstance(argument, np.ndarray | Tensor):
            found |= {f"{name}_n{axis}": extent for axis, extent in enumerate(argument.shape)}
        elif isinstance(argument, int | float):
            found[name] = argument
    return found


def _entry_values(lowered: Lowered, values: tuple[HostArgument, ...]) -> dict[str, int | float]:
    """The non-pointer slots of the arguments a launch passes, by their ABI names (`x_n0`, `n`): what the launch
    extents and the workspace counts of a plan are evaluated from."""
    return {
        slot.name: number
        for (name, kind), argument in zip(lowered.kernel.abi, values, strict=True)
        for slot, number in zip(slots(name, kind), flatten(name, kind, value_of(argument)), strict=True)
        if slot.role != "ptr"
    }


def _planned_geometry(launch: IlKernel, scalars: Mapping[str, int | float]) -> Blocks:
    """The grid and the threads a block takes that the legal IL kernel `launch` evaluates to for these arguments."""
    grid, block = il_path.extents(launch, scalars)
    return Blocks(*grid, threads=prod(block))


def _signature(argument: HostArgument, constant: bool, declared: type | None = None) -> Hashable:
    """What compiling depends on in one argument: an array's or a tensor's element type, rank and layout class, a
    struct's fields by name, and a runtime number by its dtype, since the kernel reads it as data at launch. A `Const`
    argument folds into the body, so it keys by value, read as `declared` says."""
    if isinstance(argument, np.ndarray):
        return argument.dtype, argument.ndim, layout_of(argument).specialization
    if isinstance(argument, Tensor):
        return argument.dtype, len(argument.shape), layout_of(argument).specialization
    if isinstance(argument, Form):  # a krn.math function compiles into the body, so it keys by which one it is
        return Form, argument.function.__module__, argument.function.__qualname__
    if is_dataclass(argument) and not isinstance(argument, type):
        return type(argument), tuple(
            (name, _signature(getattr(argument, name), is_const)) for name, is_const in _layout(type(argument))
        )
    if constant:
        return _constant(argument, declared)
    return argument.dtype if isinstance(argument, Scalar) else type(argument)


def _constant(argument: HostArgument, declared: type | None) -> Hashable:
    """A `Const` argument by value. A `Const[float]` takes an int it holds exactly as that float, so 2 and 2.0 are one
    plan. The repr keeps -0.0 and NaN apart, and any other value keys by its own type."""
    if (
        declared is float
        and isinstance(argument, int | float)
        and not isinstance(argument, bool)
        and (folded := float_if_exact(argument)) is not None
    ):
        return float, repr(folded)
    if isinstance(argument, Scalar):
        return argument.dtype, repr(argument.value)
    return type(argument), repr(argument)
