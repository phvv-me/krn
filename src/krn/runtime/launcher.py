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
from functools import lru_cache, partial
from hashlib import sha256
from operator import attrgetter, itemgetter
from typing import TYPE_CHECKING, TypeGuard, cast

import numpy as np

from .. import tracing
from .._devices.access import require_argument_access
from .._internals import operation
from .._internals.annotations import signature
from .._internals.forms import passed_operation
from .._internals.launch import callables, il_path
from .._internals.launch.bulk_views import bulk_tensors, check_bulk_views
from .._internals.launch.callables import admit, operand_places, operands
from .._internals.launch.capture import capture_kernel, capture_roles, constant_parameters, entry_value, steps_of
from .._internals.launch.repeat import Place, Repeat, layout_key, matches_kept, placed
from .._internals.launch.staging import Uploads
from ..backends.phased import Phased, taking
from ..compiler import space
from ..compiler.allocation import OutputPlan
from ..compiler.artifacts import keep_launch, refuse_unadmitted
from ..compiler.depth import passes
from ..compiler.dtypes import F4E2M1X2, Dtype, Kind, denominator_of, part_of, to_sketch
from ..compiler.entry_checks import checked
from ..compiler.heuristics import contract_row, region_rows, relayout_rows, route_rows, space_text, step_rows
from ..compiler.heuristics import threads as default_threads
from ..compiler.ir import ParamType, SingleBlock, StructType, TensorType, slots
from ..compiler.performance import warn_once
from ..compiler.plan import Plan, plan
from ..compiler.program.errors import StepError
from ..compiler.returns import plan_output, refuse_unawaited, refuse_unbound
from ..compiler.timing import BuildTime, measure
from ..compiler.touched import note as note_touched
from ..compiler.validity import EmptyMean, empty_mean_extents
from ..constants import AS_WRITTEN
from ..debug import Explanation
from ..enums import Hold, Match
from ..errors import (
    INFERRED,
    CaptureError,
    FormNotImplemented,
    LaunchOrigin,
    PerformanceWarning,
    TargetError,
)
from ..exceptions.group import origin_at
from ..facts.targets import REDUCTION_WARP
from ..frontend.geometry import Blocks, Items
from ..frontend.kernel import (
    Binding,
    Kernel,
    Keyword,
    View,
    hold_of,
    holds_device_values,
    sharing,
    tensors_partial,
    view_key,
)
from ..frontend.memory import Tensor
from ..layout import assertions_of, check_layouts, layout_of
from ..profile.spans import span
from ..trees import pinned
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
from .arguments import dtypes_of, number_type, struct_fields, tensor_extents
from .budget import BoundedMap
from .completion import Joined
from .constants import FEW_THREADS
from .factories import filled
from .held_calls import active as held_call
from .launch_arguments import flatten, value_of
from .program import Steps
from .settings import Settings, current_settings, snapshot_scope
from .validate import check_aliases, check_extents, refuse_host_fields, stores_as

if TYPE_CHECKING:
    from .._internals.layout import ViewDescriptor
    from ..backends.backend import Backend
    from ..backends.lowered import Lowered
    from ..backends.pinned import Pinned
    from ..backends.prepared import Prepared
    from ..backends.staged import Staged
    from ..compiler.ir import Kernel as IrKernel
    from ..frontend.geometry import Geometry
    from .api import Stream

KEPT_SHAPES = 1024
RECENT = 4
type Recorder = Callable[[Bound], Event]
_recorder: ContextVar[Recorder | None] = ContextVar("krn_launch_recorder", default=None)


class _Count:
    """A thread's last launch device and count of launches."""

    __slots__ = ("count", "device")

    def __init__(self) -> None:
        self.device: Device | None = None
        self.count = 0


class _Launched(threading.local):
    """Each thread's `_Count`, read once a launch: a thread-local read costs what three attribute reads of a plain
    object do (86 against 194 ns a launch on loki's Zen 2)."""

    def __init__(self) -> None:
        self.mine = _Count()


_launched = _Launched()


def record_launch_device(device: Device) -> None:
    """Remember the device of this thread's launch for the placement probe, and count the launch.

    A compiled launch and a native library launch count alike, and a held call's recording compares the count with its
    held launches (`launches`).
    """
    mine = _launched.mine
    mine.device = device
    mine.count += 1


def launches() -> int:
    """The launches the calling thread has queued, compiled or native, held or not."""
    return _launched.mine.count


def take_launch_device() -> Device | None:
    """The device the calling thread's last launch ran on, cleared on read so a later read sees only a launch made after
    it. None when the thread has launched nothing since it last read."""
    mine = _launched.mine
    device, mine.device = mine.device, None
    return device


def _stride_rows(arguments: Mapping[str, HostArgument]) -> tuple[tuple[str, str, str], ...]:
    """One row per device tensor argument: the byte strides and offset its view is read with, so a transposed or sliced
    view is seen as the view it is, and the layout class the specialization is keyed by."""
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
        case StructType(logical=TensorType(dtype=dtype, rank=rank, storage=storage)):
            return f"{dtype}, rank {rank}, storage {storage}"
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
SHAPED = 16


def _caller_origin(kernel: str, target: str, geometry: str, known: int = 0) -> Origin:
    """The origin of the user's call that led here: the first frame outside the krn package, past `known` frames above
    the caller that are krn's by construction, which the walk then never builds. Its line is read only when a failure
    needs it, so a launch that succeeds pays for the frame walk alone."""
    frame = sys._getframe(1 + known)
    while frame is not None and frame.f_code.co_filename.startswith(tracing.PACKAGE):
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
    ones, then the keywords in their order, then the `defaults` of the parameters the call leaves out; a tensor a
    partial binds by the partial's place and its own among those the partial binds), and the stamp of the operations
    its plan consulted."""

    prepared: Prepared
    order: tuple[Place, ...]
    stamp: operation.Stamp
    defaults: tuple[HostArgument, ...] = ()

    def operands(self, values: Sequence[Keyword]) -> tuple[HostArgument, ...]:
        """The operands of the prepared launch among a call's values; a number type is no operand."""
        held = (*values, *self.defaults) if self.defaults else values
        return tuple([value for value in placed(held, self.order) if not isinstance(value, type)])


type Call = tuple[tuple[HostArgument, ...], Launch | None, Mapping[str, Keyword]]
type HeldTensor = tuple[int, Callable[[], Tensor | None], tuple[View, Device], ViewDescriptor]
located = attrgetter("pointer", "view.byte_offset")


@dataclass(frozen=True, slots=True)
class Context:
    """The context a held call's body ran in, which its replay asks of a later call: the launch stream, device scope and
    settings, the discovery generation and the generation of the operation tables. Each launch the body held was current
    in the context the body made of it, whatever scope or stream the body opened, so a later call in the same context
    queues them as the body would (`krn.ops.held`)."""

    stream: Stream | None
    scope: Device | None
    settings: Settings
    generation: int
    operations: int

    @classmethod
    def now(cls) -> Context:
        return cls(
            current_stream.get(), current_device.get(), current_settings(), current_generation(), operation.generation()
        )

    def current(self) -> bool:
        """Whether the calling context is this one and no graph records."""
        return (
            current_stream.get() is self.stream
            and current_device.get() is self.scope
            and current_settings() is self.settings
            and _recorder.get() is None
            and current_generation() == self.generation
            and operation.generation() == self.operations
        )


class HeldLaunch:
    """A pinned launch kept with the context it was made in: the same launch stream, device scope and settings, the
    same discovery generation and operation tables, and no graph recording. A held call's recording keeps it and queues
    it again on the tensors of each later call (`replay`, `krn.ops.held`).

    It is a kernel's (`Hot`, which also takes the kernel's own calls that repeat it) or a vendor library's call of one
    problem on one stream (`krn.lang.nv.cccl`), whose pinned call reads its operands' addresses at each call. A failure
    of a kernel that can fail names the call that queued the launch."""

    __slots__ = (
        "_context",
        "_device",
        "_failing",
        "_generation",
        "_invoke",
        "_lock",
        "_name",
        "_operations",
        "_pinned",
        "_stream",
    )

    @property
    def pinned(self) -> Pinned:
        """The pinned launch it queues."""
        return self._pinned

    @property
    def replayable(self) -> bool:
        """Whether a held call may replay the launch from its operands."""
        return True

    def __call__(self, operands: tuple[HostArgument, ...]) -> None:
        """Queue the launch held to `operands`, as a vendor library's call does at each call, and tell a held call's
        recording, which may replay it."""
        self.replay(operands)
        if (recording := held_call.get()) is not None:
            recording.launched(self, operands)

    def __init__(
        self,
        pinned: Pinned,
        stream: Stream,
        device: Device,
        name: str,
        operations: int,
        failing: tuple[str, str, str] | None = None,
    ) -> None:
        """`operations` is the generation of the operation tables the launch was made under, -1 for none it can match;
        `failing` names a kernel that can fail, its target and its geometry (`_caller_origin`)."""
        self._pinned, self._stream, self._device, self._name, self._failing = pinned, stream, device, name, failing
        self._invoke = pinned.__call__
        self._context = (current_stream.get(), current_device.get(), current_settings())
        self._generation, self._operations, self._lock = device.generation, operations, threading.Lock()

    @property
    def name(self) -> str:
        return self._name

    @property
    def target(self) -> str:
        return self._device.target.arch

    def _queue(self, operands: tuple[HostArgument, ...], known: int) -> None:
        """Queue the pinned launch of `operands` on the held stream.

        `known` frames above the caller are krn's.
        """
        self._device.require_open()
        self._stream.admit(self._name, operands)
        mine = _launched.mine
        mine.device = self._device
        mine.count += 1
        if self._failing is None:
            self._invoke(operands)
            return
        token = _origin.set(_caller_origin(*self._failing, known=known))
        try:
            self._invoke(operands)
        finally:
            _origin.reset(token)

    def current(self) -> bool:
        """Whether the context is the kept call's and no operation table changed since."""
        stream, scope, settings = self._context
        return (
            current_stream.get() is stream
            and current_device.get() is scope
            and current_settings() is settings
            and _recorder.get() is None
            and current_generation() == self._generation
            and operation.generation() == self._operations
        )

    def replay(self, operands: tuple[HostArgument, ...]) -> None:
        """Queue the pinned launch held to `operands`, as a held library call does (`krn.ops.held`): tensors of the
        views of the launch's own, in the order its operands take them."""
        with self._lock:
            self._pinned.hold(operands)
            self._queue(operands, known=2)

    def takes(self, operands: tuple[HostArgument, ...]) -> bool:
        """Whether the pinned launch takes `operands`, tensors of the views of its own (`Pinned.takes`)."""
        return self._pinned.takes(operands)

    def try_replay(self, operands: tuple[HostArgument, ...]) -> bool:
        """Check and submit one independent launch."""
        if not self.takes(operands):
            return False
        self.replay(operands)
        return True


class Hot(HeldLaunch):
    """A kernel's launch that repeats the arguments of the call it was made from (`Launcher.hot`), in that call's
    context (`HeldLaunch`). A tensor may be another of the same view on the same device, storage shared alike, as the
    result a library call makes for each call is: the pinned launch is then held to the call's tensors (`Pinned.hold`),
    which the hot launch holds from then on.

    A call is matched and queued by plain loops over tuples made when the launch is held: on a host whose interpreter
    builds an iterator slowly, `all(map(...))` over five values took 0.63 us where the loops take 0.2 (loki's Zen 2)."""

    __slots__ = (
        "_bound",
        "_count",
        "_held",
        "_keys",
        "_launch",
        "_others",
        "_picks",
        "_replay",
        "_sharing",
        "_spent",
        "_structs",
        "_tensors",
    )

    @property
    def replayable(self) -> bool:
        """The recording checks frozen structs by identity. Bound tensors still prevent replay."""
        return not self._bound

    def __init__(self, pinned: Pinned, stream: Stream, launcher: Launcher, replay: Replay, call: Call) -> None:
        operations = operation.generation() if operation.current(replay.stamp) else -1
        name = launcher.kernel.name
        failing = (name, launcher.device.target.arch, launcher.geometry) if replay.prepared.fails else None
        super().__init__(pinned, stream, launcher.device, name, operations, failing)
        args, launch, kwargs = call
        values = (*args, *kwargs.values())
        self._tensors: tuple[HeldTensor, ...] = tuple(
            (at, weakref.ref(value), (view_key(value), value.device), value.view)
            for at, value in enumerate(values)
            if isinstance(value, Tensor)
        )
        self._structs = tuple((at, weakref.ref(value)) for at, value in enumerate(values) if holds_device_values(value))
        self._bound = tuple((at, Binding(value)) for at, value in enumerate(values) if tensors_partial(value))
        kept = {at for at, *_ in (*self._tensors, *self._structs, *self._bound)}
        self._others = tuple((at, value) for at, value in enumerate(values) if at not in kept)
        self._held = self._referred()
        self._spent = (
            tuple((at, _gone, view, seen) for at, _, view, seen in self._tensors),
            (*((at, _gone) for at, *_ in self._tensors), *self._structs),
        )
        self._count, self._launch, self._keys, self._sharing = len(values), launch, tuple(kwargs), sharing(values)
        self._replay = None if not kwargs and replay.order == tuple(range(len(args))) else replay
        plain = [place for place in replay.order if isinstance(place, int)] if not replay.defaults else []
        picks = [at for at in plain if not isinstance(values[at], type)]
        self._picks = (
            itemgetter(*picks)
            if self._replay is not None and len(plain) == len(replay.order) and len(picks) > 1
            else None
        )

    def _hold(self, values: Sequence[Keyword]) -> None:
        """Hold a call's own tensors and other values in place of the held call's, which they match.

        The next call of the same objects is then known by them alone (`_match`). A number kept from the held call is
        an equal one of another object, and would send every later call through the comparisons of `_near`.
        """
        self._tensors = tuple(
            (at, weakref.ref(value), view, value.view)
            for at, _, view, _ in self._tensors
            if isinstance(value := values[at], Tensor)
        )
        self._others = tuple((at, values[at]) for at, _ in self._others)
        self._held = self._referred()

    def _match(self, values: Sequence[Keyword]) -> Match | None:
        """How `values` match the held call's, None for a call that does not.

        EXACT at once when every held tensor, struct and other value is the very object of `values` and each partial
        binds what it bound, else by comparing (`_near`). The reference of a tensor that died or that a held call
        replayed returns None, so None is never the held object.
        """
        for at, ref in self._held:
            if (value := values[at]) is not ref() or value is None:
                return self._near(values)
        for at, kept in self._others:
            if values[at] is not kept:
                return self._near(values)
        return Match.EXACT if not self._bound or self._binds(values) else None

    def _binds(self, values: Sequence[Keyword]) -> bool:
        """Whether each partial that binds tensors is one of the same kernel over the same tensors and numbers."""
        return all(binding.binds(values[at]) for at, binding in self._bound)

    def _near(self, values: Sequence[Keyword]) -> Match | None:
        """How `values` that are not the held call's very objects match it (`_tensors_match`): each struct of tensors
        is the same object, each partial binds what it bound, and each other value is the same (`matches_kept`)."""
        if (
            any(values[at] is None for at, _ in self._held)
            or any(struct() is not values[at] for at, struct in self._structs)
            or not self._binds(values)
            or (self._others and not all(matches_kept(held, values[at]) for at, held in self._others))
        ):
            return None
        return self._tensors_match(values)

    def _operands(self, args: tuple[HostArgument, ...], values: Sequence[Keyword]) -> tuple[HostArgument, ...]:
        """The operands the pinned launch takes from a call that matched the held one."""
        if self._replay is None:
            return args
        if (picks := self._picks) is None:
            return self._replay.operands(values)
        return picks(values)

    def _referred(self) -> tuple[tuple[int, Callable[[], Keyword | None]], ...]:
        """The place among a call's values and the weak reference of each held tensor and struct, which `_match`
        compares."""
        return tuple((at, ref) for at, ref, *_ in (*self._tensors, *self._structs))

    def _tensors_match(self, values: Sequence[Keyword]) -> Match | None:
        """EXACT when each tensor of `values` is the held one, SIMILAR or None when some are others.

        SIMILAR is a call whose other tensors are each of the held one's view and device and share storage as the held
        ones did.
        """
        found = Match.EXACT
        for at, tensor, view, seen in self._tensors:
            if tensor() is not (value := values[at]):
                if not same_view(value, view, seen):
                    return None
                found = Match.SIMILAR
        return found if found is Match.EXACT or sharing(values) == self._sharing else None

    def operands(self, args: tuple[HostArgument, ...], kwargs: Mapping[str, Keyword]) -> tuple[HostArgument, ...]:
        """The operands the pinned launch takes for a call of `args` and `kwargs`."""
        return self._operands(args, (*args, *kwargs.values()))

    def replay(self, operands: tuple[HostArgument, ...]) -> None:
        """Queue the pinned launch held to `operands` (`HeldLaunch.replay`). The launch holds them from then on, while
        the references `_match` compares keep no tensor, so a later call of the kernel is matched by its views."""
        with self._lock:
            self._pinned.hold(operands)
            self._tensors, self._held = self._spent
            self._queue(operands, known=2)

    def take(
        self, args: tuple[HostArgument, ...], launch: Launch | None, kwargs: Mapping[str, Keyword]
    ) -> Match | None:
        """Queue the pinned launch when this call matches the held one in its context, and say how it matched.

        None for a call it does not take: other keywords, geometry or context, or values the held call's do not match.
        SIMILAR is a call of other tensors, which it holds from then on."""
        values = (*args, *kwargs.values()) if kwargs else args
        if self._structs:
            at, struct = self._structs[0]
            if at >= len(values) or struct() is not values[at]:
                return None
        if (
            len(values) != self._count
            or (launch is not self._launch and launch != self._launch)
            or ((kwargs or self._keys) and tuple(kwargs) != self._keys)
            or not self.current()
        ):
            return None
        started = tracing.perf_counter_ns() if tracing.active() else None
        with self._lock:
            if (match := self._match(values)) is None:
                return None
            operands = args if self._replay is None else self._operands(args, values)
            if match is Match.SIMILAR:
                if not self._pinned.rebind(operands):
                    return None
                self._hold(values)
            self._queue(operands, known=3)
        if (recording := held_call.get()) is not None:
            recording.launched(self, operands)
        if started is not None:
            tracing.finish(started, "replay", self._name, self._device.target.arch, "pinned")
        return match

    def try_replay(self, operands: tuple[HostArgument, ...]) -> bool:
        """Bind and submit atomically, invalidating exact tensor matches only on success."""
        with self._lock:
            if not self._pinned.rebind(operands):
                return False
            self._tensors, self._held = self._spent
            self._queue(operands, known=2)
            return True


def same_view(value: Keyword, held: tuple[View, Device], seen: ViewDescriptor) -> TypeGuard[Tensor]:
    """Whether `value` is of the held tensor's own type, a tensor's, and has its view and device.

    At once when it holds the very view the held one did, as each tensor a device allocates of one shape and type does,
    else by comparing.
    """
    if type(value) is not held[0][0] or not isinstance(value, Tensor):
        return False
    return (value.view is seen and value.device is held[1]) or (view_key(value), value.device) == held


def _gone() -> None:
    """The reference a held launch keeps for a tensor a held call replayed: it names no object."""


@contextmanager
def launched_from(origin: Origin) -> Generator[None]:
    """While the block runs, a backend's launch reports its failures from `origin`."""
    token = _origin.set(origin)
    try:
        yield
    finally:
        _origin.reset(token)


class Launcher[**P]:
    """A kernel run by a backend on one device."""

    _finalizing = staticmethod(sys.is_finalizing)

    def __init__[R](
        self,
        backend: Backend,
        device: Device,
        kernel: Kernel[P, R],
        launch: Launch | None,
        type_arguments: Mapping[str, Dtype] | None = None,
    ) -> None:
        device.require_current()
        self.backend, self.device, self.launch = backend, device, launch
        self.geometry = INFERRED if launch is None else repr(launch)
        self.type_arguments = dict(type_arguments or {})
        self.snapshot = device.settings
        self.kernel = cast("Kernel[P]", kernel)
        self.signature = signature(kernel.fn)
        self._names = tuple(self.signature.parameters)
        self._plain = all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in self.signature.parameters.values())
        self._plans: BoundedMap[Hashable, Built] = BoundedMap()
        self._traces: BoundedMap[Hashable, il_path.Trace] = BoundedMap()
        self._keyed: dict[Hashable, tuple[str, ...]] = {}
        self._sized: set[Hashable] = set()
        self._buffers: dict[Hashable, Tensor] = {}
        self._constants = constant_parameters(kernel)
        self._size_classes = lru_cache(maxsize=KEPT_SHAPES)(partial(il_path.size_classes, device.target))
        self._assertions = assertions_of(kernel.fn)
        self._lock, self._turn = threading.RLock(), threading.RLock()
        self._stepped: dict[tuple[int, ...], Steps | None] = {}
        self._recent: tuple[Repeat, ...] = ()
        self._shaped: dict[Hashable, Repeat] = {}
        self._returns: tuple[str, ...] = ()

    def __call__(self, *args: HostArgument, **kwargs: HostArgument) -> Returned:
        arguments = self.arguments(*args, **kwargs)
        if (last := self._repeated(arguments) or self._similar(arguments)) is not None:
            self.restart(last[0].staged, last[1])
            return self._handed(arguments, {})
        bound = self._encoded(arguments)
        if isinstance(bound, Steps):
            return self._awaited(bound, arguments)
        self._returns = bound.ir.returns
        self.kernel.returns = tuple((self._names.index(n), n) for n in self._returns if n in self._names)
        if not bound.ir.outputs:
            self._dispatch(bound)
            self._remember(arguments, bound)
            return self._handed(arguments, {})
        outputs = self._returned(bound)
        if not self._returns:
            return outputs[0] if len(outputs) == 1 else outputs
        return self._handed(arguments, dict(zip((handle.name for handle in bound.ir.outputs), outputs, strict=True)))

    def _encoded(self, arguments: dict[str, HostArgument]) -> Bound[P] | Steps:
        """The launch of a call, or the steps of a kernel that needs several.

        A kernel takes steps where it reduces a whole array between its loops, which one launch would do again in every
        block, and where no single launch holds it. One launch keeps every other kernel."""
        ranks = tuple(len(each.shape) if isinstance(each, np.ndarray | Tensor) else -1 for each in arguments.values())
        if ranks not in self._stepped:
            self._stepped[ranks] = self._split(arguments, folding=True)
        if (steps := self._stepped[ranks]) is not None:
            return steps
        try:
            return Bound(self, arguments)
        except CaptureError as refusal:
            self._stepped[ranks] = steps = self._stepwise(arguments, refusal)
            return steps

    def _split(self, arguments: Mapping[str, HostArgument], *, folding: bool = False) -> Steps | None:
        """The steps that Python would take through the kernel, None where it has none.

        folding: whether only those count that reduce arrays between the loops of the kernel."""
        if self.launch is not None:
            return None
        try:
            found = steps_of(self.kernel, tuple(arguments.values()), self.device.target, self.type_arguments)
        except StepError as refusal:
            if folding and not refusal.folds:
                return None
            raise
        except CaptureError:
            return None
        return None if found is None or (folding and not found[0].folds) else Steps(self, *found)

    def _stepwise(self, arguments: Mapping[str, HostArgument], refusal: CaptureError) -> Steps:
        """The steps of a kernel that no single launch holds; `refusal` where no steps hold it either."""
        if (steps := self._split(arguments)) is None or not steps.holds(arguments):
            raise refusal from None
        return steps

    def _awaited(self, steps: Steps, arguments: Mapping[str, HostArgument]) -> Returned:
        """Run a kernel of several steps, waiting for the arrays that it returns."""
        if _recorder.get() is not None:
            raise self._unrecorded(steps, "a graph records")
        event, returned = steps.submit(arguments)
        if returned is not None:
            event.wait()
        return returned

    def _unrecorded(self, steps: Steps, what: str) -> CaptureError:
        """The refusal of a kernel of several steps where one launch is asked for."""
        return CaptureError(
            steps.module.span(steps.program.fn),
            f"`{self.kernel.name}` runs in several launches, and {what} one launch at a time. Instead: call it by "
            "itself, or write each step as a kernel of its own",
        )

    def _handed(self, arguments: Mapping[str, HostArgument], allocated: Mapping[str, Tensor]) -> Returned:
        """What a kernel that ends `return out` gives back, in the order of the `return`.
        That is each returned parameter as the call passed it, beside the arrays the launch allocated."""
        if not self._returns:
            return None
        found = tuple(allocated.get(name) or cast("Tensor", arguments[name]) for name in self._returns)
        return found[0] if len(found) == 1 else found

    def check(self, arguments: Mapping[str, HostArgument]) -> None:
        """The checks every launch runs: the device is current, every tensor argument is memory this device owns or a
        verified contract admits, no argument is a kernel, no struct field is a NumPy array, each `type[X]` parameter
        takes a number type, each array has the literal extents its annotation declares, and each array has the
        layout its `Annotated` assertions declare."""
        self.device.require_current()
        self.device.require_open()
        for owner in argument_owners(arguments.values()):
            require_argument_access(self.device, owner)
        constants = self._constants
        for name, argument in arguments.items():
            admit(f"{self.kernel.name}(): `{name}`", argument)
            refuse_host_fields(name, argument, self.device.target.arch)
            if name in constants:
                number_type(self.kernel.name, name, argument)
        check_extents(self.kernel.name, self.kernel.extents(), arguments)
        check_layouts(self.kernel.name, self._assertions, arguments)

    @staticmethod
    def _resources(
        lowered: Lowered, scalars: Mapping[str, int | float], launch: Geometry, planned: Plan
    ) -> tuple[tuple[Blocks, ...], tuple[int | None, ...]]:
        grids = tuple(il_path.planned_blocks(phase.il, scalars) for phase in lowered.phases)
        if not grids:
            grids = (
                launch
                if isinstance(launch, Blocks) and launch.threads is not None
                else Blocks(*planned.grid, threads=planned.threads),
            )
        return grids, tuple(phase.lowered.shared_bytes for phase in lowered.phases) or (lowered.shared_bytes,)

    def launch_resources(self, *args: HostArgument, **kwargs: HostArgument) -> tuple[Blocks, int | None]:
        """Read one launch from the compiled plan without recapturing roles or formatting the IR."""
        arguments = self.arguments(*args, **kwargs)
        ir, lowered = self.plan(arguments)
        values = operands(ir, arguments)
        geometry = self._geometry(ir, values)
        scalars = _entry_scalars(ir, values)
        launch = geometry if lowered.launch is None else il_path.planned_blocks(lowered.launch, scalars)
        (grid,), (shared,) = self._resources(lowered, scalars, launch, plan(ir, geometry, self.device.target))
        return grid, shared

    def explain(self, *args: HostArgument, **kwargs: HostArgument) -> Explanation:
        """The capture roles, steps, regions, contract, relayouts, backend decisions and geometry of the call on this
        backend, without launching it."""
        arguments = self.arguments(*args, **kwargs)
        if isinstance(steps := self._encoded(arguments), Steps):
            return steps.explain(arguments)
        ir, lowered = self.plan(arguments)
        key = self._current_key(arguments, self._key(arguments))
        trace = self._traces[key]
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
        scalars = _entry_scalars(ir, values)
        launch = geometry if lowered.launch is None else il_path.planned_blocks(lowered.launch, scalars)
        sizes = il_path.workspace_sizes(lowered.phases, scalars)
        grids, shared = self._resources(lowered, scalars, launch, planned)
        return Explanation(
            kernel=ir.name,
            bodies=tuple(phase.lowered.kernel.name for phase in lowered.phases) or (ir.name,),
            grids=grids,
            shared_bytes=shared,
            workspace_bytes=sum((dtype.bits * count + 7) // 8 for dtype, count in sizes.values()),
            cache=sha256(repr(key).encode()).hexdigest()[:16],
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
            planned=trace.planned_text,
            source_map=trace.source_map,
            compiler_choices=trace.compiler_choices,
            build_id=lowered.key,
            trees=trace.trees,
            reads=tuple(sorted(".".join(path) for path in space.reads(ir))),
            writes=tuple(sorted(".".join(path) for path in ir.written)),
        )

    def submit(self, *args: HostArgument, **kwargs: HostArgument) -> Event:
        arguments = self.arguments(*args, **kwargs)
        if (last := self._repeated(arguments)) is not None:
            return self.resubmit(last[0].staged, last[1])
        bound = self._encoded(arguments)
        if isinstance(bound, Steps):
            if _recorder.get() is not None or bound.returns:
                raise self._unrecorded(bound, "an event waits for")
            return bound.submit(arguments)[0]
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
        """Drop `repeat` from the recent launches once a tensor it was encoded from is gone.

        The launch kept for its layouts then holds none of their storage (`Staged.released`). A process that is
        exiting forgets nothing: its modules' names are gone by then."""
        if self._finalizing():
            return
        self._recent = tuple(kept for kept in self._recent if kept is not repeat)
        repeat.staged = repeat.staged.released()

    def _remember(self, arguments: Mapping[str, HostArgument], bound: Bound[P]) -> None:
        """Keep the launch `bound` just encoded, so the same call submits it again (`_repeated`)."""
        if (staged := bound.staged) is None:
            return
        names, bindings = tuple(arguments), operand_places(arguments)
        places = tuple(names.index(name) if name in names else bindings[name] for name, _ in bound.ir.params)
        self.keep(arguments, staged, places, bound.stamp)

    def keep(
        self, arguments: Mapping[str, HostArgument], staged: Staged, places: tuple[Place, ...], stamp: operation.Stamp
    ) -> None:
        """Keep an encoded launch of `arguments`, which takes those at `places`."""
        repeat = Repeat(staged, tuple(arguments.values()), places, stamp, self._forget)
        self._recent = (repeat, *self._recent[: RECENT - 1])
        if (key := layout_key(tuple(arguments.values()))) is not None:
            self._shaped.pop(key, None)
            self._shaped[key] = repeat
            if len(self._shaped) > SHAPED:
                del self._shaped[next(iter(self._shaped))]

    def _repeated(self, arguments: Mapping[str, HostArgument]) -> tuple[Repeat, tuple[HostArgument, ...]] | None:
        """A recent encoded launch and the values it takes, for a call of the arguments it was encoded from."""
        if not (recent := self._recent) or _recorder.get() is not None:
            return None
        given = tuple(arguments.values())
        for repeat in recent:
            if (values := repeat.operands(given)) is not None:
                return repeat, values
        return None

    def _similar(self, arguments: Mapping[str, HostArgument]) -> tuple[Repeat, tuple[HostArgument, ...]] | None:
        """An encoded launch of earlier tensors of the same layouts, encoded again for these, and the values it
        takes."""
        if _recorder.get() is not None or (key := layout_key(tuple(arguments.values()))) is None:
            return None
        if key not in self._shaped or not operation.current((kept := self._shaped[key]).stamp):
            return None
        for owner in argument_owners(arguments.values()):
            require_argument_access(self.device, owner)
        values = tuple(placed(tuple(arguments.values()), kept.places))
        return Repeat(kept.staged.rebound(values), (), kept.places, kept.stamp, self._forget), values

    def replay_of(
        self, args: tuple[HostArgument, ...], kwargs: Mapping[str, HostArgument], names: tuple[str, ...]
    ) -> Replay | None:
        """The prepared launch of the call of `args` and `kwargs`, which `replay` queues for later calls.

        A parameter the call leaves out takes its default, which the replay holds after the call's values.
        """
        arguments = self.arguments(*args, **kwargs)
        if (found := self._repeated(arguments) or self._similar(arguments)) is None:
            return None
        repeat = found[0]
        called = {name: place for place, name in enumerate((*self._names[: len(args)], *names))}
        omitted: dict[str, int] = {}
        order: list[Place] = []
        for place in repeat.places:
            position, bound = (place, None) if isinstance(place, int) else place
            name = self._names[position]
            if (slot := called.get(name)) is None:
                slot = omitted.setdefault(name, len(called) + len(omitted))
            order.append(slot if bound is None else (slot, bound))
        if (prepared := repeat.staged.prepare()) is None:
            return None
        defaults = tuple(arguments[name] for name in omitted)
        return Replay(prepared=prepared, order=tuple(order), stamp=repeat.stamp, defaults=defaults)

    def replay(self, replay: Replay, operands: tuple[HostArgument, ...]) -> bool:
        """Queue `replay` on `operands`, taken by its `order` from a call that matched its own."""
        if _recorder.get() is not None or not operation.current(replay.stamp):
            return False
        started = tracing.perf_counter_ns() if tracing.active() else None
        if not replay.prepared.fails:
            replay.prepared.start(self._stream(operands), operands)
        else:
            token = _origin.set(_caller_origin(self.kernel.name, self.device.target.arch, self.geometry))
            try:
                replay.prepared.start(self._stream(operands), operands)
            finally:
                _origin.reset(token)
        if started is not None:
            tracing.finish(started, "replay", self.kernel.name, self.device.target.arch, "encoded")
        return True

    def hot(self, replay: Replay, call: Call) -> Hot | None:
        """The hot launch of a call `replay` serves: its prepared launch pinned to the call's own tensors."""
        args, _, kwargs = call
        operands = replay.operands((*args, *kwargs.values()))
        if _recorder.get() is not None:
            return None
        stream = self._stream(operands)
        if (pinned := replay.prepared.pin(stream, operands)) is None:
            return None
        return Hot(pinned, stream, self, replay, call)

    def _stream(self, values: tuple[HostArgument, ...]) -> Stream:
        """The launch stream, ready for an encoded launch of `values`."""
        self.device.require_current()
        self.device.require_open()
        record_launch_device(self.device)
        stream = self.device.launch_stream()
        stream.admit(self.kernel.name, values)
        return stream

    def bind(self, *args: HostArgument, **kwargs: HostArgument) -> Bound[P]:
        bound = self._bound(*args, **kwargs)
        refuse_unbound(bound.ir)
        return bound

    def _bound(self, *args: HostArgument, **kwargs: HostArgument) -> Bound[P]:
        arguments = self.arguments(*args, **kwargs)
        try:
            return Bound(self, arguments)
        except CaptureError as refusal:
            steps = self._stepwise(arguments, refusal)
            raise self._unrecorded(steps, "a bound launch encodes") from None

    def _dispatch(self, bound: Bound[P]) -> Event:
        """Record the launch into the graph that is being recorded, else submit it."""
        if (record := _recorder.get()) is not None:
            return record(bound)
        return bound.submit(planned=True)

    def _returned(self, bound: Bound[P]) -> tuple[Tensor, ...]:
        """Launch a kernel that returns arrays and wait for it, so the arrays are complete when handed back.
        A graph that records the call cannot wait, and a pool worker would wait on the lane that its own thread
        drains."""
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
        return outputs

    def arguments(self, *args: HostArgument, **kwargs: HostArgument) -> dict[str, HostArgument]:
        """The call's arguments by parameter name, with the defaults filled in. A call that does not bind is refused
        under the kernel's name, as a Python call is."""
        if self._plain and not kwargs and len(args) == len(self._names):
            return dict(zip(self._names, args, strict=True))
        rest = self._names[len(args) :]
        if self._plain and len(kwargs) == len(rest) and all(name in kwargs for name in rest):
            return {**dict(zip(self._names, args, strict=False)), **{name: kwargs[name] for name in rest}}
        try:
            bound = self.signature.bind(*args, **kwargs)
        except TypeError as error:
            raise TypeError(f"{self.kernel.name}(): {error}") from error
        bound.apply_defaults()
        return dict(bound.arguments)

    def plan(self, arguments: Mapping[str, HostArgument]) -> tuple[IrKernel, Lowered]:
        """Capture, admit, lower and compile the kernel for these arguments once per signature."""
        found = self.planned(arguments)
        return found[0], found[1]

    def planned(self, arguments: Mapping[str, HostArgument]) -> Built:
        """The plan of `plan`, with the stamp of the operations its capture consulted.

        A key's plan lays the grid out as the kernel tiles it, and serves every call of the key whose grid the device
        launches that way. A call whose grid it does not (ten times the rows, past the blocks an NVIDIA GPU takes along
        y) takes a plan built for it, where the grid pass folds the grid onto x. A folded plan holds the grid of the
        call it was built for, so it serves the calls of those exact extents alone."""
        self.check(arguments)
        started, times = tracing.specialization_start() if tracing.active() else (None, None)
        with self._lock:
            general = self._key(arguments)
            key = self._current_key(arguments, general)
            hit = key is not None
            exact = hit and key != general
            if key is None:
                key = self._build_under(arguments, times, exact=False)
                exact = il_path.holds_grid(self._plans[key][1].launch)
            found = self._plans[key]
            trace = self._traces[key] if started is not None else None
        note_touched(found[0])
        if found[2]:
            space.check_empty_means(found[0], found[2], tuple(operands(found[0], arguments).values()))
        check_bulk_views(found[3], arguments)
        _refuse_adopted(found[0], arguments)
        if not exact and not self._launches(found, arguments):
            with self._lock:
                key = self._build_under(arguments, times, exact=True)
                found = self._plans[key]
                hit = False
                trace = self._traces[key] if started is not None else None
        if started is not None and trace is not None:
            tracing.finish(
                started,
                "specialization",
                self.kernel.name,
                self.device.target.arch,
                "cached" if hit else "built",
                source_map=trace.source_map,
                compiler_choices=trace.compiler_choices,
                build_times=tuple(times or ()),
                build_id=found[1].key,
            )
        return found

    def adopt(self, ir: IrKernel, arguments: Mapping[str, HostArgument]) -> dict[str, HostArgument]:
        """The arguments with each Python number on a scalar parameter converted to that parameter's type by the
        kernel-literal rule, so `2.0` on an f32 parameter is an f32 and `300` on a u8 parameter raises OverflowError
        naming it."""
        declared = dict(ir.params)
        return {name: _adopted(self.kernel.name, name, declared.get(name), value) for name, value in arguments.items()}

    def _key(self, arguments: Mapping[str, HostArgument]) -> Hashable:
        """The specialization key of a call: its signature (`_base`), the value of each entry int that an earlier
        capture of that signature folded, and its size classes where that capture works on whole rows.

        A plan built for n=1024 so serves n=2048 where n was not folded, and a plain loop has one plan for all sizes."""
        base = self._base(arguments)
        sizes = self._sizes(arguments) if base in self._sized else ()
        return base, tuple(self._keyed_values(base, arguments).items()), sizes

    def _exact_key(self, arguments: Mapping[str, HostArgument], general: Hashable) -> Hashable:
        """The key of a plan that serves these arguments' extents and numbers alone.

        A plan with a folded grid is one."""
        exact = tuple(
            tuple(value.shape) if isinstance(value, np.ndarray | Tensor) else value
            for value in arguments.values()
            if isinstance(value, np.ndarray | Tensor | int | float)
        )
        return general, exact

    def _current_key(self, arguments: Mapping[str, HostArgument], general: Hashable) -> Hashable | None:
        """Prefer a current plan for these exact extents over a general one."""
        for key in (self._exact_key(arguments, general), general):
            if key in self._plans and operation.current(self._plans[key][4]):
                return key
        return None

    def _build_under(
        self, arguments: Mapping[str, HostArgument], times: list[BuildTime] | None, *, exact: bool
    ) -> Hashable:
        """Build the plan of these arguments, keep it and return its key.

        The key is the one of their exact extents where `exact`, where the grid pass folded the plan's grid, which
        then holds the grid of this call, or where the launch has more than `FEW_THREADS`; else their specialization
        key. The caller holds the lock."""
        base = self._base(arguments)
        with operation.recording() as consulted:
            ir, lowered, trace, keyed = self._build(arguments, self._keyed_values(base, arguments), times)
        stamp = operation.stamp_of(consulted)
        self._keyed[base] = tuple(name for name, _ in keyed)
        if trace.sized:
            self._sized.add(base)
        folded = exact or il_path.holds_grid(lowered.launch) or not trace.most_threads
        general = self._key(arguments)
        key = self._exact_key(arguments, general) if folded else general
        self._plans[key] = (ir, lowered, empty_mean_extents(ir), bulk_tensors(ir), stamp)
        self._traces[key] = trace
        return key

    def _launches(self, built: Built, arguments: Mapping[str, HostArgument]) -> bool:
        """Whether the device launches the grid of the plan `built` at these arguments' extents, in the few threads
        that the plan was made for."""
        ir, lowered = built[0], built[1]
        values = operands(ir, arguments)
        launched = self._launched(ir, lowered, self._geometry(ir, values), values)[1]
        try:
            self.device.require_grid(ir.name, (launched.x, launched.y, launched.z))
        except TargetError:
            return False
        return _threads(launched) <= FEW_THREADS

    def _sizes(self, arguments: Mapping[str, HostArgument]) -> tuple[Hashable, ...]:
        """The size classes of each array argument (`il_path.size_classes`), never its extents.

        A row's threads and chunks follow from its length and from how many rows there are, so a plan serves another
        size only in the same class."""
        return tuple(
            (name, self._size_classes(tuple(value.shape)))
            for name, value in arguments.items()
            if isinstance(value, np.ndarray | Tensor)
        )

    def _keyed_values(self, base: Hashable, arguments: Mapping[str, HostArgument]) -> dict[str, int]:
        """The entry ints that captures of the signature `base` folded, with the values this call gives them."""
        found = {name: entry_value(arguments, name) for name in self._keyed.get(base, ())}
        return {name: value for name, value in found.items() if value is not None}

    def _base(self, arguments: Mapping[str, HostArgument]) -> Hashable:
        """The signature of a call: the settings it was prepared under, the launch, and what compiling depends on in
        each argument. `PYTHONBREAKPOINT` is read at capture, where `0` drops a breakpoint, so it is keyed too."""
        constants = self._constants
        return (
            self.snapshot.key,
            tuple((what, where, str(tree)) for what, where, tree in pinned()),
            os.environ.get("PYTHONBREAKPOINT"),
            repr(self.launch),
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
        kernel returns is allocated for this launch and passed after the declared arguments, so the launch fills it."""
        event, outputs, _ = self._run(ir, lowered, arguments, planned=planned)
        return event, outputs

    def staged(
        self, ir: IrKernel, lowered: Lowered, arguments: Mapping[str, HostArgument], *, planned: bool = False
    ) -> tuple[Event, Staged | None]:
        """`run` for a launch that may be submitted again: its event and the encoded launch."""
        event, _, staged = self._run(ir, lowered, arguments, planned=planned)
        return event, staged

    def _run(
        self, ir: IrKernel, lowered: Lowered, arguments: Mapping[str, HostArgument], *, planned: bool
    ) -> tuple[Event, tuple[Tensor, ...], Staged | None]:
        """The launch of `run`: its event, the arrays the kernel returns, and the encoded launch of `staged`."""
        if not planned:
            self.check(arguments)
        plans = [plan_output(handle, arguments, target=self.device.target.arch) for handle in ir.outputs]
        with span(f"allocate {ir.name} outputs") if plans else nullcontext():
            outputs = {plan.name: self._allocate(plan) for plan in plans}
        if plans and all(plan.zero_work for plan in plans) and ir.written <= {(plan.name,) for plan in plans}:
            record_launch_device(self.device)
            stream = self.device.launch_stream()
            event = Joined(()) if stream.capturing else stream.record()
            return event, tuple(outputs.values()), None
        event, staged = self.into(ir, lowered, arguments, outputs, fixed=not outputs)
        return event, tuple(outputs.values()), staged

    def into(
        self,
        ir: IrKernel,
        lowered: Lowered,
        arguments: Mapping[str, HostArgument],
        outputs: Mapping[str, Tensor],
        *,
        fixed: bool = True,
    ) -> tuple[Event, Staged | None]:
        """Launch the kernel with the arrays that it fills given.

        fixed: whether a later launch fills the same arrays, so that this one is encoded to be submitted again."""
        record_launch_device(self.device)
        values = checked(ir, operands(ir, arguments))
        self.device.launch_stream().keep_launch(ir.name, (*values.values(), *outputs.values()))
        fixed = fixed and Hold.HOST not in map(hold_of, arguments.values())
        return self._started(ir, lowered, values, outputs, fixed=fixed)

    def _started(
        self,
        ir: IrKernel,
        lowered: Lowered,
        values: Mapping[str, HostArgument],
        outputs: Mapping[str, Tensor],
        *,
        fixed: bool,
    ) -> tuple[Event, Staged | None]:
        """Upload the host arrays, launch the kernel and settle the copies back."""
        geometry = self._geometry(ir, values)
        self._admit(ir, lowered, geometry, values)
        uploads = Uploads(self.device, {**values, **outputs}, ir)
        passed = tuple(uploads.arguments.values())
        launched, staged = self._launch(lowered, passed, self.device.launch_stream(), geometry, fixed=fixed)
        event = uploads.settle(launched)
        if any(holds_host_array(argument) for argument in values.values()):
            event.wait()
        return event, staged

    def _admit(self, ir: IrKernel, lowered: Lowered, geometry: Geometry, values: Mapping[str, HostArgument]) -> None:
        """Refuse a grid or a reduction the device cannot run, before anything is uploaded.

        The grid is the one the plan launches where it sets its own, as a folded grid does, and the reduction is a
        whole-tensor one."""
        planned, launched = self._launched(ir, lowered, geometry, values)
        self.device.require_grid(ir.name, (launched.x, launched.y, launched.z))
        self._refuse_single_block(ir, planned, values)

    def _launched(
        self, ir: IrKernel, lowered: Lowered, geometry: Geometry, values: Mapping[str, HostArgument]
    ) -> tuple[Plan, Blocks]:
        """The plan of a launch at `geometry` and the blocks it launches, the lowering's own where it sets them."""
        with snapshot_scope(self.snapshot):
            planned = plan(ir, geometry, self.device.target)
        if lowered.launch is None:
            return planned, Blocks(*planned.grid, threads=planned.threads)
        return planned, il_path.planned_blocks(lowered.launch, _entry_scalars(ir, values))

    def _refuse_single_block(self, ir: IrKernel, planned: Plan, values: Mapping[str, HostArgument]) -> None:
        """Refuse a whole-tensor reduction this launch runs in more than one block, and one with no value."""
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
        return filled(plan.allocation.shape, plan.fill, dtype, self.device)

    def _geometry(self, ir: IrKernel, values: Mapping[str, HostArgument]) -> Geometry:
        """The launch of one call: the geometry the caller names, else one thread per element of the longest SIMT
        returned array, else the geometry the body's loops and tiles give. `values` are the kernel's operands."""
        if self.launch is not None:
            space.check_item_extents(ir, values)
            space.refuse_unused_axes(ir, self.launch)
            return self.launch
        if simt := [handle for handle in ir.outputs if handle.simt]:
            space.check_item_extents(ir, values)
            return Items(max(space.evaluate(handle.shape[0], values) for handle in simt))
        if space.runs_once(ir):
            message = "it has no loop over `items`, so one thread runs it: write `for i in items(n)` for passes at once"
            warn_once(ir.name, self.device.target.arch, "sequential", message, PerformanceWarning, ir.span)
        return space.geometry(ir, tuple(values.values()), default_threads(ir, current_settings(), self.device.target))

    def _build(
        self, arguments: Mapping[str, HostArgument], keyed: Mapping[str, int], times: list[BuildTime] | None
    ) -> tuple[IrKernel, Lowered, il_path.Trace, tuple[tuple[str, int], ...]]:
        """The kernel compiled for `arguments`, with its loops over rows as written where nothing builds them."""
        try:
            return self._build_form(arguments, keyed, times)
        except FormNotImplemented:
            if AS_WRITTEN in keyed:
                raise
        return self._build_form(arguments, {**keyed, AS_WRITTEN: 1}, times)

    def _build_form(
        self, arguments: Mapping[str, HostArgument], keyed: Mapping[str, int], times: list[BuildTime] | None
    ) -> tuple[IrKernel, Lowered, il_path.Trace, tuple[tuple[str, int], ...]]:
        """Capture, admit, lower and compile the kernel, with the entry ints `keyed` folded at capture."""
        values = tuple(arguments.values())
        target = self.device.target
        refuse_unadmitted(self.backend, target)
        with snapshot_scope(self.snapshot):
            captured = measure(
                times, "capture", capture_kernel, self.kernel, values, target, self.type_arguments, keyed
            )
            ir = captured.kernel
            named = checked(ir, operands(ir, arguments))
            found = dtypes_of(tuple(self.signature.parameters), values, target.arch)
            hosted = {name for name, value in arguments.items() if isinstance(value, np.ndarray)}
            _refuse_dtype_mismatch(self.kernel.name, ir, found, hosted)
            geometry = self._geometry(ir, named)
            threads = plan(ir, geometry, target).threads
            self.device.require_block_threads(self.kernel.name, threads)
            measure(times, "admit", self.backend.admit, ir, target, geometry)
            pins = frozenset(name for name, kind in self._constants.items() if kind is not type)
            numbers = {name: v for name in pins if isinstance(v := arguments[name], int | float)}
            folded = {**dict(captured.keyed), **numbers}
            extents = _entry_scalars(ir, named)
            for most_threads in (FEW_THREADS, 0):
                lowered, trace = il_path.lowered(
                    ir,
                    self.backend,
                    target,
                    geometry,
                    threads,
                    folded,
                    pins,
                    extents,
                    grid_limits=self.device.adapter.limits.max_grid,
                    most_threads=most_threads,
                    named=self.launch is not None,
                    times=times,
                )
                if _threads(self._launched(ir, lowered, geometry, named)[1]) <= FEW_THREADS:
                    break
            keep_launch(self.backend, lowered)
            return lowered.kernel, measure(times, "compile", self._compiled, lowered), trace, captured.keyed

    def _compiled(self, lowered: Lowered) -> Lowered:
        """`lowered` compiled by the backend. A plan of several launches compiles each of its phases, and not itself:
        its own kernel is the declared signature, which no phase takes."""
        if not lowered.phases:
            return self.backend.compile(lowered)
        compiled = (replace(phase, lowered=self.backend.compile(phase.lowered)) for phase in lowered.phases)
        return replace(lowered, phases=tuple(compiled))

    def _workspace(self, stream: Stream, lowered: Lowered, name: str, dtype: Dtype, count: int) -> Tensor:
        """The device buffer of the workspace `name` of this plan on `stream`, kept across calls at the largest count
        asked."""
        key = (id(stream), lowered.key, name)
        with self._lock:
            held = self._buffers.get(key)
            if held is None or held.shape[0] < count:
                held = self._buffers[key] = self.device._empty(to_sketch(dtype), count)
        return held

    def _launch_phases(
        self, lowered: Lowered, values: tuple[HostArgument, ...], stream: Stream, *, fixed: bool
    ) -> tuple[Event, Staged | None]:
        """Launch the phases of a plan in order on one stream, each with its workspaces after the call's values; and
        the encoded launch of them all, where the backend encodes every phase."""
        scalars = _entry_values(lowered, values)
        sizes = il_path.workspace_sizes(lowered.phases, scalars)

        def workspaces(on: Stream) -> tuple[HostArgument, ...]:
            return tuple(self._workspace(on, lowered, name, dtype, count) for name, (dtype, count) in sizes.items())

        shared, order = (*values, *workspaces(stream)), {name: at for at, name in enumerate(sizes, len(values))}
        takes = [
            taking([*range(len(values)), *(order[il_path.buffer_name(each)] for each in phase.il.workspaces)])
            for phase in lowered.phases
        ]
        launches = [
            (phase.lowered, take(shared), il_path.planned_blocks(phase.il, scalars), stream)
            for phase, take in zip(lowered.phases, takes, strict=True)
        ]
        staged = [self.backend.stage(*each) for each in launches] if fixed else []
        if staged and None not in staged:
            stream.admit(lowered.kernel.name, values)
            encoded = tuple((each, take) for each, take in zip(staged, takes, strict=True) if each is not None)
            phased = Phased(encoded, workspaces, stream, self._turn)
            return phased.submit(stream, values), phased
        with self._turn:
            events = [self.backend.launch(*each) for each in launches]
        return events[-1], None

    def _launch(
        self,
        lowered: Lowered,
        values: tuple[HostArgument, ...],
        stream: Stream,
        geometry: Geometry,
        *,
        fixed: bool,
    ) -> tuple[Event, Staged | None]:
        """Launch on the backend."""
        name = lowered.kernel.name
        origin = _caller_origin(name, self.device.target.arch, self.geometry)
        with snapshot_scope(self.snapshot), launched_from(origin):
            if lowered.phases:
                return self._launch_phases(lowered, values, stream, fixed=fixed)
            if lowered.launch is not None:
                geometry = il_path.planned_blocks(lowered.launch, _entry_values(lowered, values))
            staged = self.backend.stage(lowered, values, geometry, stream) if fixed else None
            if staged is None:
                return self.backend.launch(lowered, values, geometry, stream), None
            stream.admit(name, values)
            return staged.submit(stream, values), staged


class Bound[**P]:
    """A launch whose arguments are already encoded: the kernel is captured, admitted and compiled once for them."""

    def __init__(self, launcher: Launcher[P], arguments: dict[str, HostArgument]) -> None:
        self.launcher = launcher
        self.prefix: tuple[HostArgument, ...] = ()
        self.kept: dict[str, HostArgument] = {}
        self._prepare(arguments)

    def __call__(self) -> None:
        started = tracing.perf_counter_ns() if tracing.active() else None
        if (staged := self.staged) is not None:
            self.launcher.restart(staged, self._operands)
        else:
            self.submit()
        if started is not None:
            tracing.finish(started, "bound", self.launcher.kernel.name, self.launcher.device.target.arch)

    def refuse_aliases(self) -> None:
        """Refuse two arrays of this launch whose bytes overlap when one is written."""
        check_aliases(tensor_extents(self.ir, tuple(operands(self.ir, self.arguments).values())))

    def submit(self, *, planned: bool = False) -> Event:
        """Launch the bound arguments. A launch that is not kept encoded re-runs the checks, since what it passes may
        have changed since `bind`, unless `planned` says the caller planned these arguments in the same call."""
        if (staged := self.staged) is not None:
            return self.launcher.resubmit(staged, self._operands)
        event, self.staged = self.launcher.staged(self.ir, self.lowered, self.arguments, planned=planned)
        return event

    def rebind(self, *args: HostArgument, **kwargs: HostArgument) -> None:
        """Overwrite the encoded pointers and scalars for the next batch, and plan the launch again for them.

        The bound receiver and bracketed tile sizes stay."""
        if twice := self.kept.keys() & kwargs.keys():
            raise TypeError(
                f"{self.launcher.kernel.name}: {', '.join(sorted(twice))} is named in the brackets and in the call; "
                "name it once"
            )
        self._prepare(self.launcher.arguments(*self.prefix, *args, **self.kept, **kwargs))

    def _prepare(self, arguments: dict[str, HostArgument]) -> None:
        """Plan the launch for these arguments, then hold them as the kernel's parameters take them."""
        self.ir, self.lowered, *_, self.stamp = self.launcher.planned(arguments)
        self.arguments = self.launcher.adopt(self.ir, arguments)
        self.staged: Staged | None = None
        self._operands = tuple(operands(self.ir, self.arguments).values())


def _adopted(kernel: str, name: str, declared: ParamType | None, value: HostArgument) -> HostArgument:
    """A Python number passed to a scalar parameter, as that parameter's type, and a `Fraction` passed to a rational
    one, checked part by part."""
    if isinstance(declared, Dtype) and isinstance(value, bool | int | float) and not isinstance(value, np.generic):
        return declared.literal(value, f"`{name}` of {kernel}()")
    if isinstance(declared, Dtype) and declared.is_rational and isinstance(value, Fraction):
        num, den = value.as_integer_ratio()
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
    A parameter typed by a type variable takes its argument's type, so only a declared element type can differ."""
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


def _entry_scalars(ir: IrKernel, operands_: Mapping[str, HostArgument]) -> dict[str, int | float]:
    """The entry scalars of a call and the extents of its arrays, by the names the IL entry signature gives them: a
    number by its parameter name and an array's axis as `x_n0`, from which the IL evaluates the launch."""
    found: dict[str, int | float] = {}
    pending = [(name, kind, operands_[name]) for name, kind in ir.params]
    for name, kind, argument in pending:
        if isinstance(kind, StructType):
            pending += [
                (f"{name}.{part}", each, argument[part] if isinstance(argument, Mapping) else getattr(argument, part))
                for part, each in kind.fields
            ]
        elif isinstance(kind, TensorType) and isinstance(argument, np.ndarray | Tensor):
            found |= {f"{name}_n{axis}": extent for axis, extent in enumerate(argument.shape)}
        elif isinstance(argument, int | float | np.generic | Scalar):
            number = value_of(argument, name)
            found |= {name: number} if isinstance(number, int | float) else {}
    return found


def _entry_values(lowered: Lowered, values: tuple[HostArgument, ...]) -> dict[str, int | float]:
    """The non-pointer slots of the arguments a launch passes, by their ABI names (`x_n0`, `n`): what the launch
    extents and the workspace counts of a plan are evaluated from."""
    return {
        slot.name: number
        for (name, kind), argument in zip(lowered.kernel.abi, values, strict=True)
        for slot, number in zip(slots(name, kind), flatten(name, kind, value_of(argument, name)), strict=True)
        if slot.role != "ptr"
    }


def _threads(launched: Blocks) -> int:
    """The threads of a whole launch."""
    return launched.x * launched.y * launched.z * (launched.threads or 1)


def _signature(argument: HostArgument, constant: bool, declared: type | None = None) -> Hashable:
    """What compiling depends on in one argument.

    That is an array's or a tensor's element type, rank, layout class and whether an axis is empty, a struct's fields
    by name, a bool and the name of a version by value, since the capture folds both, and a runtime number by its
    dtype, since the kernel reads it as data at launch, with a plain int's sign: a count of 1 or more, as an extent of
    an array with no empty axis is, needs no check where it divides (`Guarded`)."""
    if isinstance(argument, bool | np.bool_):
        return bool, bool(argument)
    if isinstance(argument, str):
        return str, argument
    if isinstance(argument, np.ndarray):
        return argument.dtype, argument.ndim, layout_of(argument).specialization, 0 in argument.shape
    if isinstance(argument, Tensor):
        return argument.dtype, len(argument.shape), layout_of(argument).specialization, 0 in argument.shape
    if (function := passed_operation(argument)) is not None:
        return passed_operation, function.__module__, function.__qualname__
    if is_dataclass(argument) and not isinstance(argument, type):
        return type(argument), tuple(
            (name, _signature(getattr(argument, name), is_const)) for name, is_const in struct_fields(type(argument))
        )
    if constant:
        return _constant(argument, declared)
    if isinstance(argument, int):
        return int, argument > 0
    return argument.dtype if isinstance(argument, Scalar) else type(argument)


def _float_if_exact(value: int | float) -> float | None:
    """The float that `value` folds to, or None when an int is not exact as one or overflows a float."""
    try:
        folded = float(value)
    except OverflowError:
        return None
    return None if isinstance(value, int) and folded != value else folded


def _constant(argument: HostArgument, declared: type | None) -> Hashable:
    """A folded argument by value. A `float` takes an int it holds exactly as that float, so 2 and 2.0 are one
    plan. The repr keeps -0.0 and NaN apart, and any other value keys by its own type."""
    if (
        declared is float
        and isinstance(argument, int | float)
        and not isinstance(argument, bool)
        and (folded := _float_if_exact(argument)) is not None
    ):
        return float, repr(folded)
    if isinstance(argument, Scalar):
        return argument.dtype, repr(argument.value)
    return type(argument), repr(argument)
