"""Library calls held for their repeats (`held`). A call of a held function that does on its devices only what a replay
repeats, allocations, views of what it allocated or was given, and held launches (`HeldLaunch`: a kernel's, or a vendor
library's call of one problem on one stream), is recorded. Once two calls for the same fixed operands agree,
a later call of the same views, other values and context runs the recording in place of the body: it allocates,
views and queues the launches held to its own tensors, where a view that only launches reading storages take is the
tensor it views from the same byte. Anything else a body does on a device spoils its recording
(`krn.runtime.held_calls`), so such a call always runs its body, and after `MISSES` such calls in a row the next `REST`
run it unrecorded: a body that calls a vendor library through no held launch pays for its recording rarely."""

import logging
import weakref
from collections.abc import Callable, Generator, Hashable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields
from enum import Enum, auto
from functools import partial, update_wrapper
from math import prod
from threading import Lock
from time import perf_counter_ns
from typing import TYPE_CHECKING, TypeGuard, cast

from .. import receipts, tracing
from .._internals.launch.repeat import matches_kept
from ..frontend.kernel import Keyword, View, holds_device_values, numbers_partial, sharing, view_key
from ..frontend.memory import Tensor
from ..profile import launches as profiling
from ..profile.ladder import register_held
from ..runtime import held as retention
from ..runtime.held_calls import Recorder, active
from ..runtime.launcher import Context, HeldLaunch, launches, same_view
from ..runtime.words import as_words, matches_words
from ..structure import Decision, structure
from . import modifiers

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from .._internals.layout import ViewDescriptor
    from ..runtime.api import Device, HostArgument
    from ..types.numbers.floating import Selector
    from ..types.numbers.scalar import Scalar

MISSES = 3
RECENT = 4
REST = 64

log = logging.getLogger(__name__)

type Returned = Tensor | tuple[Returned, ...] | int | float | complex | str | None
type Told = (
    tuple[Tensor, type[Scalar] | Selector, tuple[int, ...]]
    | tuple[HeldLaunch, tuple[tuple[HostArgument, ...], int | None]]
)


class Absent(Enum):
    """The answer of a held call that does not replay the call it was asked to."""

    ABSENT = auto()


@dataclass(frozen=True, slots=True)
class Empty:
    """An allocation of the call's: `device._empty(dtype, *shape)`, which `make` does as the device prepared it."""

    device: Device
    dtype: type[Scalar] | Selector
    shape: tuple[int, ...]
    make: Callable[[], Tensor]

    def made(self, tensors: Sequence[Tensor]) -> Tensor:
        return self.make()

    def reshaped(self, view: ViewDescriptor) -> Callable[[], Tensor] | None:
        """Allocate a returned reshape directly only when it covers the same dense storage."""
        if prod(view.shape) != prod(self.shape):
            return None
        dense = view.contiguous(
            view.shape, itemsize=view.itemsize, dtype=view.dtype, owner=view.owner, device=view.device
        )
        if view != dense:
            return None
        return self.device._maker(self.dtype, *view.shape)

    def same(self, other: Made) -> bool:
        return (
            isinstance(other, Empty)
            and self.device is other.device
            and matches_kept(self.dtype, other.dtype)
            and self.shape == other.shape
        )


@dataclass(frozen=True, slots=True)
class Viewed:
    """A view of the storage of the tensor at slot `base`."""

    base: int
    view: ViewDescriptor

    def made(self, tensors: Sequence[Tensor]) -> Tensor:
        return tensors[self.base]._alias(self.view)

    def same(self, other: Made) -> bool:
        if not isinstance(other, Viewed) or type(self) is not type(other):
            return False
        return self.base == other.base and _view_of(self.view) == _view_of(other.view)


@dataclass(frozen=True, slots=True)
class WordView(Viewed):
    """Reconstruct a typed alias for profiled replay."""

    def made(self, tensors: Sequence[Tensor]) -> Tensor:
        return as_words(tensors[self.base])


@dataclass(frozen=True, slots=True)
class Member:
    """Borrow a tensor from a frozen argument already matched by identity."""

    ref: weakref.ReferenceType[Tensor]
    offset: int

    def made(self, tensors: Sequence[Tensor]) -> Tensor:
        value = self.ref()
        assert value is not None
        return value

    def same(self, other: Made) -> bool:
        return isinstance(other, Member) and self.ref() is other.ref() and self.ref() is not None


type Made = Empty | Viewed | Member


@dataclass(frozen=True, slots=True)
class Alias:
    """A view a replay does not make: only launches that read storages (`Pinned.addressed`) take it, and it starts
    where the tensor at slot `base` does, so they take that tensor in its place."""

    base: int

    def made(self, tensors: Sequence[Tensor]) -> Tensor:
        return tensors[self.base]


@dataclass(frozen=True, slots=True)
class Scratch:
    """A private allocation that a replay reuses (`private_workspace`)."""

    tensor: Tensor

    def made(self, tensors: Sequence[Tensor]) -> Tensor:
        return self.tensor


type Step = Made | Alias | Scratch
type Fixed = tuple[tuple[int, weakref.ReferenceType[DataclassInstance]], ...]


def same_fixed(left: Fixed, right: Fixed) -> bool:
    return len(left) == len(right) and all(
        i == j and a() is b() and a() is not None for (i, a), (j, b) in zip(left, right, strict=True)
    )


@dataclass(frozen=True, slots=True)
class Queued:
    """A held launch: its operands with 0 where `fills` puts the tensor of a slot, (place, slot) each."""

    hot: HeldLaunch
    template: tuple[HostArgument, ...]
    fills: tuple[tuple[int, int], ...]
    fixed: Fixed
    owner: int | None

    def operands(self, tensors: Sequence[Tensor]) -> tuple[HostArgument, ...]:
        operands = list(self.template)
        for at, slot in self.fills:
            operands[at] = tensors[slot]
        for at, ref in self.fixed:
            value = ref()
            assert value is not None
            operands[at] = value
        return tuple(operands)

    def same(self, other: Queued) -> bool:
        return (
            self.hot is other.hot
            and self.owner == other.owner
            and self.fills == other.fills
            and same_fixed(self.fixed, other.fixed)
            and all(map(matches_kept, self.template, other.template, strict=True))
        )


@dataclass(frozen=True, slots=True)
class Slot:
    """A result that is the tensor of a slot."""

    slot: int

    def built(self, tensors: Sequence[Tensor]) -> Returned:
        return tensors[self.slot]

    def same(self, other: Part) -> bool:
        return isinstance(other, Slot) and self.slot == other.slot


@dataclass(frozen=True, slots=True)
class Parts:
    """A result that is a tuple of results."""

    parts: tuple[Part, ...]

    def built(self, tensors: Sequence[Tensor]) -> Returned:
        return tuple(part.built(tensors) for part in self.parts)

    def same(self, other: Part) -> bool:
        return (
            isinstance(other, Parts)
            and len(self.parts) == len(other.parts)
            and all(mine.same(theirs) for mine, theirs in zip(self.parts, other.parts, strict=True))
        )


@dataclass(frozen=True, slots=True)
class Kept:
    """A result the call returns as it is: a number, a string, None, or a tensor it neither got nor made."""

    value: Returned

    def built(self, tensors: Sequence[Tensor]) -> Returned:
        return self.value

    def same(self, other: Part) -> bool:
        return isinstance(other, Kept) and matches_kept(self.value, other.value)


type Part = Slot | Parts | Kept


class Recording(Recorder):
    """The device work of one call of a held function as the runtime tells it, read once the call returns: its tensors
    by slot (the call's own in the order they come, then each one it made), its allocations and the views of its
    tensors that a launch takes or the call returns, and its launches, each operand a slot or a value as it is.

    Slots and storages are keyed by `id`: every tensor keyed is alive until `read` returns, held by `values` or `told`,
    and a tensor compares by value (and an allocation hashes its fields), where a slot is one object.
    """

    context: Context
    decisions: list[tuple[Decision, int | None]]
    current: int | None = None
    private: tuple[int, ...] = ()
    fixed: Fixed
    inputs: tuple[int, ...]
    made: list[Made]
    others: tuple[tuple[int, Keyword], ...]
    queued: list[Queued]
    result: Part
    sharing: tuple[int, ...]
    tensors: tuple[tuple[int, tuple[View, Device], ViewDescriptor, weakref.ReferenceType[Tensor]], ...]
    told: list[Told]
    _slots: dict[int, int]
    _storages: dict[int, tuple[int, Tensor]]

    def __init__(self, values: Sequence[Keyword], keys: tuple[str, ...]) -> None:
        self.values = tuple(modifiers.bind(v) if isinstance(v, partial) and numbers_partial(v) else v for v in values)
        self.keys, self.count, self.spoiled, self.context = keys, len(values), False, Context.now()
        self.decisions = []
        self.told, self.made, self.queued, self._slots, self._storages = [], [], [], {}, {}

    def _part(self, value: Returned) -> Part | None:
        """The result as the slots and values a replay builds it from; None for one it cannot build."""
        if isinstance(value, Tensor):
            slot = self._place(value)
            return Kept(value) if slot is None else Slot(slot)
        if type(value) is tuple:
            parts: list[Part] = []
            for each in value:
                if (part := self._part(each)) is None:
                    return None
                parts.append(part)
            return Parts(tuple(parts))
        return Kept(value) if value is None or isinstance(value, int | float | complex | str) else None

    def _member(self, tensor: Tensor) -> Tensor | None:
        """Find a field used separately or through a view of its storage."""
        for _, ref in self.fixed:
            owner = ref()
            assert owner is not None
            for field in fields(owner):
                value = getattr(owner, field.name)
                if isinstance(value, Tensor) and value._storage_id == tensor._storage_id:
                    return value
        return None

    def _place(self, tensor: Tensor) -> int | None:
        """The slot of `tensor`, its own or a new one for a view of a slot's storage.

        None for a tensor the call was not given and did not make, which a replay passes as it is.
        """
        if (slot := self._slots.get(id(tensor))) is not None:
            return slot
        if (found := self._storages.get(tensor._storage_id)) is None:
            if not self.fixed or (source := self._member(tensor)) is None:
                return None
            self.made.append(Member(weakref.ref(source), source.view.byte_offset))
            base = self._slot(source)
            if tensor is source:
                return base
        else:
            base, source = found
        if tensor.dtype is source.dtype:
            self.made.append(Viewed(base, tensor.view))
        elif matches_words(source, tensor):
            self.made.append(WordView(base, tensor.view))
        else:
            self.spoiled = True
            return None
        return self._slot(tensor)

    def _read_told(self) -> None:
        """Read each allocation and held launch in the order the runtime told them."""
        for told in self.told:
            match told:
                case (HeldLaunch() as hot, (operands, owner)):
                    fills = tuple(
                        (at, slot)
                        for at, operand in enumerate(operands)
                        if isinstance(operand, Tensor) and (slot := self._place(operand)) is not None
                    )
                    fixed = tuple((at, weakref.ref(arg)) for at, arg in enumerate(operands) if holds_device_values(arg))
                    if any(not any(ref() is given() for _, given in self.fixed) for _, ref in fixed):
                        self.spoiled = True
                        return
                    filled = {at for at, _ in fills} | {at for at, _ in fixed}
                    template = tuple(0 if at in filled else operand for at, operand in enumerate(operands))
                    self.queued.append(Queued(hot, template, fills, fixed, owner))
                case (tensor, dtype, shape):
                    self.made.append(Empty(tensor.device, dtype, shape, tensor.device._maker(dtype, *shape)))
                    self._slot(tensor)

    def _read_values(self) -> bool:
        """Read the call's values, False when a struct or a partial holds a tensor a replay could not match.

        Each tensor's view and slot are kept, and every other value; `inputs` places each slot of the call's own among
        its tensors.
        """
        found = [(at, value) for at, value in enumerate(self.values) if isinstance(value, Tensor)]
        self.fixed = tuple(
            (at, weakref.ref(value)) for at, value in enumerate(self.values) if holds_device_values(value)
        )
        if self.fixed and any(self._member(tensor) is not None for _, tensor in found):
            return False
        fixed = {at for at, _ in self.fixed}
        self.others = tuple(
            (at, value) for at, value in enumerate(self.values) if not isinstance(value, Tensor) and at not in fixed
        )
        if any(isinstance(value, partial) and not numbers_partial(value) for _, value in self.others):
            return False
        self.tensors = tuple(
            (at, (view_key(tensor), tensor.device), tensor.view, weakref.ref(tensor)) for at, tensor in found
        )
        inputs: list[int] = []
        for at, (_, tensor) in enumerate(found):
            if id(tensor) not in self._slots:
                inputs.append(at)
                self._slot(tensor)
        self.inputs, self.sharing = tuple(inputs), sharing(tensor for _, tensor in found)
        return True

    def _slot(self, tensor: Tensor) -> int:
        slot = self._slots[id(tensor)] = len(self._slots)
        self._storages.setdefault(tensor._storage_id, (slot, tensor))
        return slot

    def allocated(self, tensor: Tensor, dtype: type[Scalar] | Selector, shape: tuple[int, ...]) -> None:
        self.told.append((tensor, dtype, shape))

    def launched(self, hot: HeldLaunch, operands: tuple[HostArgument, ...]) -> None:
        self.spoiled |= not hot.replayable
        self.told.append((hot, (operands, self.current)))

    def read(self, result: Returned, queued: int) -> bool:
        """Read the told work against the call's values and result, False for a call a replay cannot repeat.

        `queued` counts the launches the call queued, held or not. The recording keeps none of the call's tensors after.
        """
        held = sum(isinstance(told[0], HeldLaunch) for told in self.told)
        if self.spoiled or held == 0 or held != queued or not self._read_values():
            return False
        self._read_told()
        part = self._part(result)
        self.private = tuple(self._slots.get(key, -1) for key in self.private)
        self.values, self.told, self._slots, self._storages = (), [], {}, {}
        if part is None or self.spoiled:
            return False
        self.result = part
        return True

    def same(self, other: Recording) -> bool:
        """Whether `other` recorded the same work for the same views and values."""
        return (
            self.keys == other.keys
            and self.decisions == other.decisions
            and same_fixed(self.fixed, other.fixed)
            and [t[:2] for t in self.tensors] == [t[:2] for t in other.tensors]
            and [at for at, _ in self.others] == [at for at, _ in other.others]
            and all(
                matches_kept(mine, theirs) for (_, mine), (_, theirs) in zip(self.others, other.others, strict=True)
            )
            and (self.inputs, self.sharing) == (other.inputs, other.sharing)
            and len(self.made) == len(other.made)
            and all(mine.same(theirs) for mine, theirs in zip(self.made, other.made, strict=True))
            and len(self.queued) == len(other.queued)
            and all(mine.same(theirs) for mine, theirs in zip(self.queued, other.queued, strict=True))
            and self.private == other.private
            and self.result.same(other.result)
        )

    def spoil(self) -> None:
        self.spoiled = True


@dataclass(frozen=True, slots=True)
class Split:
    """A replay in its parts: `match` places the call's tensors among the recording's, `current` checks the call's
    context, `allocate` makes the call's tensors, `queue` builds each launch's operands of such tensors, checks and
    queues them, and `launches` holds each launch to one such set."""

    match: Callable[[], list[Tensor] | tuple[HostArgument, ...] | None]
    current: Callable[[], bool]
    allocate: Callable[[], Sequence[Tensor]]
    queue: Callable[[Sequence[Tensor]], bool]
    launches: tuple[tuple[HeldLaunch, tuple[HostArgument, ...]], ...]
    workspace_bytes: int = 0


@dataclass(frozen=True, slots=True)
class Binding:
    """One launch takes the first `width` inputs, fresh storage and a recorded tail."""

    width: int
    make: Callable[[], Tensor]
    hot: HeldLaunch
    tail: tuple[HostArgument, ...]
    kind: tracing.Binding


def private_workspace(*buffers: Tensor) -> None:
    """Allow held replay to reuse these scratch allocations on a single stream.

    Call only for private temporaries initialized before every read. No aliases may escape.
    """
    recording = active.get()
    if isinstance(recording, Recording):
        recording.private += tuple(map(id, buffers))


class Workspace:
    """The steps of a recording with its private allocations made once, for one submission at a time.

    Two threads that queued one call's launches in turns would read each other's scratch, so the second makes its own.
    `made` holds every step and `lean` those a launch of bare addresses needs."""

    def __init__(self, recording: Recording, lean: Sequence[Step]) -> None:
        first = len(recording.inputs)
        scratch = {
            at: Scratch(step.make())
            for at, step in enumerate(recording.made)
            if first + at in recording.private and isinstance(step, Empty)
        }
        self.made, self.lean = (
            tuple(scratch.get(at, step) for at, step in enumerate(steps)) for steps in (recording.made, lean)
        )
        self.nbytes = sum(structure(each.tensor).nbytes for each in scratch.values())
        self.lock = Lock()


class HeldCall:
    """A recording that a later call of the same views, values and context replays: it allocates and views its
    tensors, then queues each launch held to them once every launch takes them (`HeldLaunch.takes`)."""

    __slots__ = (
        "_context",
        "_count",
        "_decisions",
        "_direct",
        "_inputs",
        "_keys",
        "_lean",
        "_made",
        "_others",
        "_places",
        "_queued",
        "_result",
        "_sharing",
        "_workspace",
        "fixed",
        "leading",
        "pair_refs",
        "position",
    )

    def __call__(self, values: tuple[Keyword, ...], keys: tuple[str, ...]) -> Returned | Absent:
        """The result of replaying the recording for a call of `values` under the keywords `keys`, or ABSENT."""
        placed = self._placed(values, keys)
        if placed is None or receipts.session() is not None or not self._context.current():
            return Absent.ABSENT
        if isinstance(placed, list):
            return self._replayed(values, placed)
        direct = self._direct
        assert direct is not None
        result = direct.make()
        operands = (*placed, result, *direct.tail)
        return result if self._submit(direct.hot, operands, direct.kind) else Absent.ABSENT

    def __init__(self, recording: Recording) -> None:
        self._count, self._keys, self._inputs = recording.count, recording.keys, recording.inputs
        self._context = recording.context
        self._decisions = tuple(recording.decisions)
        self.fixed = recording.fixed
        self.position, self.leading = self.fixed[0] if self.fixed else (0, None)
        self._places, self._others, self._sharing = recording.tensors, recording.others, recording.sharing
        self._made, self._queued, self._result = tuple(recording.made), tuple(recording.queued), recording.result
        self._lean = self._unviewed(recording)
        self._workspace = Workspace(recording, self._lean) if recording.private else None
        self._direct = self._binding()
        self.pair_refs = self._originals()

    def pair(self, values: tuple[HostArgument, HostArgument]) -> Tensor | Absent:
        """Replay after the caller has matched both original operands."""
        if not self._context.current():
            return Absent.ABSENT
        direct = self._direct
        assert direct is not None
        result = direct.make()
        operands = (*values, result, *direct.tail) if direct.tail else (values[0], values[1], result)
        return result if direct.hot.try_replay(operands) else Absent.ABSENT

    def _originals(self) -> tuple[Callable[[], HostArgument | None], Callable[[], HostArgument | None]] | None:
        """Two positional inputs can reuse their recorded order by identity."""
        if self._count != 2 or self._keys or self._direct is None or self._direct.kind != "direct":
            return None
        refs: dict[int, Callable[[], HostArgument | None]] = dict(self.fixed)
        refs.update((at, ref) for at, _, _, ref in self._places)
        return refs[0], refs[1]

    def _allocated(
        self, placed: list[Tensor], workspace: Workspace | None = None, *, fresh: bool = False
    ) -> list[Tensor]:
        """Build launch arguments, keeping original views for profiling."""
        tensors = placed if fresh and len(placed) == len(self._inputs) else [placed[at] for at in self._inputs]
        made, lean = (self._made, self._lean) if workspace is None else (workspace.made, workspace.lean)
        for step in made if profiling.session is not None else lean:
            tensors.append(step.made(tensors))
        return tensors

    def _binding(self) -> Binding | None:
        """Recognize a single output and an uninterrupted prefix of launch operands."""
        count = len(self._places)
        width = count + len(self.fixed)
        if len(self._queued) != 1 or len(self._inputs) != count or any(i < width for i, _ in self._others):
            return None
        queued = self._queued[0]
        if not same_fixed(self.fixed, queued.fixed) or not self._in_order(queued, count, width):
            return None
        if (make := self._output(count, queued)) is None:
            return None
        kind = "direct" if not self._others and len(self._made) == 1 else "prefix"
        return Binding(width, make, queued.hot, queued.template[width + 1 :], kind)

    def _in_order(self, queued: Queued, count: int, width: int) -> bool:
        """Only pointer-only views can stand in for their inputs."""
        slots = list(range(count))
        slots.extend(made.base if isinstance(made, Alias) else count + i for i, made in enumerate(self._lean))
        fills = tuple((at, slots[slot]) for at, slot in queued.fills)
        inputs = tuple((place[0], slot) for slot, place in enumerate(self._places))
        return fills == (*inputs, (width, count))

    def _output(self, count: int, queued: Queued) -> Callable[[], Tensor] | None:
        """Collapse a full output reshape only for a launch that uses bare addresses."""
        if not self._lean or not isinstance(output := self._lean[0], Empty):
            return None
        if self._result == Slot(count) and all(isinstance(step, Alias) for step in self._lean[1:]):
            return output.make
        last = self._lean[-1]
        if not queued.hot.pinned.addressed or type(last) is not Viewed or last.base != count:
            return None
        if self._result != Slot(count + len(self._lean) - 1) or not all(
            isinstance(step, Alias) for step in self._lean[1:-1]
        ):
            return None
        return output.reshaped(last.view)

    def _unviewed(self, recording: Recording) -> tuple[Made | Alias, ...]:
        """The recording's allocations and views, each view an `Alias` of its base where only launches that read
        storages take it and it starts at its base's first byte: the call's own tensors start where the recorded ones
        did, and an allocation at its storage's first byte. A view the result or another view reads is made."""
        starts = [recording.tensors[at][2].byte_offset for at in self._inputs]
        starts += [
            made.view.byte_offset if isinstance(made, Viewed) else made.offset if isinstance(made, Member) else 0
            for made in self._made
        ]
        read = {made.base for made in self._made if isinstance(made, Viewed)} | set(_slots(self._result))
        for queued in self._queued:
            if not queued.hot.pinned.addressed:
                read.update(slot for _, slot in queued.fills)
        first = len(self._inputs)
        return tuple(
            Alias(made.base)
            if isinstance(made, Viewed) and first + at not in read and made.view.byte_offset == starts[made.base]
            else made
            for at, made in enumerate(self._made)
        )

    def _queue(
        self, values: tuple[Keyword, ...], tensors: Sequence[Tensor], binding: tracing.Binding = "template"
    ) -> bool:
        """Submit one ordinary launch directly, and validate a full group before queueing its first launch."""
        if len(self._queued) == 1 and not tracing.active():
            queued = self._queued[0]
            return queued.hot.try_replay(queued.operands(tensors))
        held = [(queued.hot, queued.operands(tensors)) for queued in self._queued]
        for hot, operands in held:
            if not hot.takes(operands):
                return False
        if tracing.active():
            return self._traced(held, binding, values)
        for hot, operands in held:
            hot.replay(operands)
        return True

    def _replayed(self, values: tuple[Keyword, ...], placed: list[Tensor]) -> Returned | Absent:
        """Queue every launch on the call's tensors, with the held scratch unless another thread is using it."""
        workspace = self._workspace
        if workspace is None or not workspace.lock.acquire(blocking=False):
            tensors = self._allocated(placed, fresh=True)
            return self._result.built(tensors) if self._queue(values, tensors) else Absent.ABSENT
        try:
            tensors = self._allocated(placed, workspace, fresh=True)
            return self._result.built(tensors) if self._queue(values, tensors, "workspace") else Absent.ABSENT
        finally:
            workspace.lock.release()

    def _submit(self, hot: HeldLaunch, operands: tuple[HostArgument, ...], binding: tracing.Binding) -> bool:
        if not tracing.active():
            return hot.try_replay(operands)
        return hot.takes(operands) and self._traced(((hot, operands),), binding, operands)

    def _traced(
        self,
        held: Sequence[tuple[HeldLaunch, tuple[HostArgument, ...]]],
        binding: tracing.Binding,
        values: Sequence[Keyword],
    ) -> bool:
        """Report replacements against the original recording, before any launch."""
        rebound = tuple(at for at, _, _, ref in self._places if ref() is not values[at])
        replay = tracing.Replay(binding=binding, rebound=rebound)
        calls: list[tracing.Invocation] = []
        outer = tracing.current_invocation()
        for choice, index in self._decisions:
            parent = calls[index] if index is not None else outer
            call = tracing.Invocation(decision=choice, parent=parent)
            calls.append(call)
            with tracing.scheduled(call):
                tracing.finish(
                    perf_counter_ns(), "plan", choice.operation, choice.target, choice.implementation, decision=choice
                )
        for queued, (hot, operands) in zip(self._queued, held, strict=True):
            owner = calls[queued.owner] if queued.owner is not None else None
            with (
                tracing.scheduled(owner),
                tracing.observe("replay", hot.name, hot.target, replay),
            ):
                hot.replay(operands)
        return True

    def _known(self, values: Sequence[Keyword]) -> bool:
        """Compare non-tensor inputs by identity first, then by value."""
        for at, held in self._others:
            given = values[at]
            if given is not held and not matches_kept(held, given):
                return False
        return True

    def _placed(
        self, values: tuple[Keyword, ...], keys: tuple[str, ...]
    ) -> list[Tensor] | tuple[HostArgument, ...] | None:
        """Return a launch prefix or collect a mutable list for the replay template."""
        if len(values) != self._count or keys != self._keys or (self._others and not self._known(values)):
            return None
        for at, ref in self.fixed:
            if values[at] is not ref() or values[at] is None:
                return None
        direct = self._direct
        if direct is not None and (direct.kind == "direct" or profiling.session is None):
            inputs = values[: direct.width]
            return inputs if self._compatible(inputs) else None
        return self._views(values)

    def _matches_pair(self, values: tuple[Keyword, ...]) -> TypeGuard[tuple[HostArgument, HostArgument]]:
        """Only live operands match. Replacements take normal dispatch."""
        pair = self.pair_refs
        return (
            pair is not None
            and values[0] is not None
            and pair[0]() is values[0]
            and values[1] is not None
            and pair[1]() is values[1]
        )

    def _original_pair(self, values: tuple[Keyword, ...]) -> tuple[HostArgument, HostArgument] | None:
        return values if self._matches_pair(values) else None

    def _compatible(self, inputs: tuple[Keyword, ...]) -> TypeGuard[tuple[HostArgument, ...]]:
        """Reuse live inputs directly. A replacement needs the full view and sharing check."""
        for at, _, _, ref in self._places:
            if (original := ref()) is None or inputs[at] is not original:
                return self._views(inputs) is not None
        return True

    def _views(self, values: Sequence[Keyword]) -> list[Tensor] | None:
        """The same live tensors already have the recorded views and sharing pattern."""
        placed: list[Tensor] = []
        unchanged = True
        for at, held, seen, ref in self._places:
            value = values[at]
            original = ref()
            if original is not None and value is original:
                placed.append(original)
            elif same_view(value, held, seen):
                placed.append(value)
                unchanged = False
            else:
                return None
        if not unchanged:
            for step in self._made:
                if (
                    isinstance(step, Member)
                    and (field := step.ref()) is not None
                    and any(t._storage_id == field._storage_id for t in placed)
                ):
                    return None
        return placed if unchanged or len(placed) < 2 or sharing(placed) == self._sharing else None

    def split(self, values: tuple[Keyword, ...], keys: tuple[str, ...] | None) -> Split | None:
        """Time the operator's identity match or the general call's argument binding."""
        match = partial(self._original_pair, values) if keys is None else partial(self._placed, values, keys)
        if (placed := match()) is None:
            return None
        if isinstance(placed, tuple):
            direct = self._direct
            assert direct is not None
            inputs = placed
            return Split(
                match,
                self._context.current,
                lambda: [direct.make()],
                lambda outputs: self._submit(direct.hot, (*inputs, outputs[0], *direct.tail), direct.kind),
                ((direct.hot, (*inputs, direct.make(), *direct.tail)),),
            )
        workspace = self._workspace
        tensors = self._allocated(placed, workspace)
        return Split(
            match,
            self._context.current,
            partial(self._allocated, placed, workspace),
            partial(self._queue, values, binding="template" if workspace is None else "workspace"),
            tuple((each.hot, each.operands(tensors)) for each in self._queued),
            0 if workspace is None else workspace.nbytes,
        )


class Held(retention.Held):
    """A library function held for its repeats: see the module. A recording holds the workspaces its launches read, so
    `krn.cache.clear` drops the recordings too."""

    def __call__(self, *args: Keyword, **kwargs: Keyword) -> Returned:
        if active.get() is not None or (tracing.active() and tracing.observing_branches()):
            return self._function(*args, **kwargs)
        if kwargs:
            values, keys = (*args, *kwargs.values()), tuple(kwargs)
        else:
            values, keys = args, ()
        for call in self._calls:
            if call.leading is not None and (
                call.position >= len(values) or call.leading() is not values[call.position]
            ):
                continue
            result = call.__call__(values, keys)
            if result is not Absent.ABSENT:
                if not call.fixed and call is not self._calls[0]:
                    self._lead(call)
                return result
        if self._holds is not None and not self._holds(*args):
            return self._function(*args, **kwargs)
        return self._recorded(values, keys, args, kwargs)

    def __init__(self, function: Callable[..., Returned], holds: Callable[..., bool] | None = None) -> None:
        """holds: whether a call of these positional arguments is recorded.
        It serves a function that passes some calls on to another held function, which then holds and traces them
        itself."""
        self._function, self._name = function, getattr(function, "__qualname__", function)
        self._holds = holds
        self._calls: tuple[HeldCall, ...] = ()
        self._pending: tuple[Recording, ...] = ()
        self._misses = self._rest = 0
        update_wrapper(self, function)
        self.hold()

    def clear(self) -> None:
        self._calls, self._pending, self._misses, self._rest = (), (), 0, 0

    def pair(self, left: HostArgument, right: HostArgument) -> Tensor | Absent:
        """Try a recorded two-input launch before resolving general overloads."""
        if tracing.active() or active.get() is not None or receipts.session() is not None:
            return Absent.ABSENT
        if left is None or right is None:
            return Absent.ABSENT
        for call in self._calls:
            refs = call.pair_refs
            if refs is None or refs[0]() is not left or refs[1]() is not right:
                continue
            if (result := call.pair((left, right))) is not Absent.ABSENT:
                return result
        return Absent.ABSENT

    def _keep(self, recording: Recording | None) -> None:
        """Confirm consecutive recordings per fixed operand, even across rotating inputs."""
        self._misses = 0 if recording is not None else self._misses + 1
        if self._misses == MISSES:
            self._misses, self._rest = 0, REST
        if recording is None:
            self._pending = ()
            return
        for index, previous in enumerate(self._pending):
            if same_fixed(recording.fixed, previous.fixed):
                self._pending = self._pending[:index] + self._pending[index + 1 :]
                if recording.same(previous):
                    self._calls = (HeldCall(recording), *self._calls)[:RECENT]
                    log.info("%s holds a call: later calls of its views and context replay its work", self._name)
                    return
                break
        self._pending = (recording, *self._pending)[:RECENT]

    def _lead(self, call: HeldCall) -> None:
        """Put first a recording that answered a call, as one made for the call would be.

        A call asks the recordings in order, and each that refuses compared the call's values first: a cell whose
        tensors an older recording takes paid the newer ones' refusals at every call (layer norm of one float32
        value after the cells of three other types, 24.2 us against 12.5 on Grace)."""
        self._calls = (call, *(other for other in self._calls if other is not call))

    def _recorded(
        self, values: tuple[Keyword, ...], keys: tuple[str, ...], args: tuple[Keyword, ...], kwargs: dict[str, Keyword]
    ) -> Returned:
        """The body's result for `args` and `kwargs`, run with a recording of its work, which `_keep` takes."""
        if self._rest:
            self._rest -= 1
            return self._function(*args, **kwargs)
        recording, start = Recording(values, keys), launches()
        token = active.set(recording)
        try:
            returned = self._function(*args, **kwargs)
        finally:
            active.reset(token)
        self._keep(recording if recording.read(returned, launches() - start) else None)
        return returned


register_held(Held.__call__.__code__, HeldCall.__call__.__code__, Absent.ABSENT)
register_held(Held.pair.__code__, HeldCall.pair.__code__, Absent.ABSENT)


@contextmanager
def selected(start: int, choice: Decision) -> Generator[None]:
    """Keep the owning decision of each launch, even when recording without tracing."""
    with tracing.scheduled(choice):
        if tracing.active():
            tracing.finish(start, "selection", choice.operation, choice.target, choice.implementation, decision=choice)
        recording = active.get()
        previous = recording.current if isinstance(recording, Recording) else None
        if isinstance(recording, Recording):
            recording.current = len(recording.decisions)
            recording.decisions.append((choice, previous))
        try:
            yield
        finally:
            if isinstance(recording, Recording):
                recording.current = previous


def held[**P, R: Returned](function: Callable[P, R]) -> Callable[P, R]:
    """`function` held for its repeats (`Held`)."""
    return cast("Callable[P, R]", Held(function))


def held_when[**P, R: Returned](holds: Callable[..., bool]) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """`held` for the calls whose positional arguments `holds` accepts; the others run the function."""
    return lambda function: cast("Callable[P, R]", Held(function, holds))


def _slots(part: Part) -> Iterator[int]:
    """The slots a result is built from."""
    match part:
        case Slot(slot=slot):
            yield slot
        case Parts(parts=parts):
            for each in parts:
                yield from _slots(each)


def _view_of(view: ViewDescriptor) -> Hashable:
    return view.shape, view.byte_strides, view.dtype, view.device, view.byte_offset, view.base_mod_16
