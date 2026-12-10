"""Library calls held for their repeats (`held`). A call of a held function that does on its devices only what a replay
repeats, allocations, views of what it allocated or was given, and held launches (`HeldLaunch`: a kernel's, or a vendor
library's call of one problem on one stream), is recorded. Once two calls in a row record the same work, which the log
says, a later call of the same views, other values and context runs the recording in place of the body: it allocates,
views and queues the launches held to its own tensors, where a view that only launches reading storages take is the
tensor it views from the same byte. Anything else a body does on a device spoils its recording
(`krn.runtime.held_calls`), so such a call always runs its body, and after `MISSES` such calls in a row the next `REST`
run it unrecorded: a body that calls a vendor library through no held launch pays for its recording rarely."""

import logging
from collections.abc import Callable, Hashable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial, update_wrapper
from typing import TYPE_CHECKING, cast

from .. import receipts
from .._internals.launch.repeat import matches_kept
from ..frontend.kernel import Keyword, View, holds_device_values, sharing, tensors_partial, view_key
from ..frontend.memory import Tensor
from ..profile import launches as profiling
from ..runtime.held_calls import Recorder, active
from ..runtime.launcher import Context, HeldLaunch, launches, same_view

if TYPE_CHECKING:
    from .._internals.layout import ViewDescriptor
    from ..runtime.api import Device, HostArgument
    from ..types.numbers.floating import Selector
    from ..types.numbers.scalar import Scalar

MISSES = 2  # the calls in a row no replay repeats that rest the recording, as two in a row that agree hold it
RECENT = 4  # the recordings a held function replays: calls that alternate a few problems each meet their own
REST = 64  # the calls a rest runs unrecorded: a recording costs a few us, so two in 66 calls cost 0.3% of a 40 us call

log = logging.getLogger(__name__)

type Returned = Tensor | tuple[Returned, ...] | int | float | complex | str | None
type Told = tuple[Tensor, type[Scalar] | Selector, tuple[int, ...]] | tuple[HeldLaunch, tuple[HostArgument, ...]]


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
        return isinstance(other, Viewed) and self.base == other.base and _view_of(self.view) == _view_of(other.view)


type Made = Empty | Viewed


@dataclass(frozen=True, slots=True)
class Alias:
    """A view a replay does not make: only launches that read storages (`Pinned.addressed`) take it, and it starts
    where the tensor at slot `base` does, so they take that tensor in its place."""

    base: int

    def made(self, tensors: Sequence[Tensor]) -> Tensor:
        return tensors[self.base]


@dataclass(frozen=True, slots=True)
class Queued:
    """A held launch: its operands with 0 where `fills` puts the tensor of a slot, (place, slot) each."""

    hot: HeldLaunch
    template: tuple[HostArgument, ...]
    fills: tuple[tuple[int, int], ...]

    def operands(self, tensors: Sequence[Tensor]) -> tuple[HostArgument, ...]:
        operands = list(self.template)
        for at, slot in self.fills:
            operands[at] = tensors[slot]
        return tuple(operands)

    def same(self, other: Queued) -> bool:
        return (
            self.hot is other.hot
            and self.fills == other.fills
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
    inputs: tuple[int, ...]
    made: list[Made]
    others: tuple[tuple[int, Keyword], ...]
    queued: list[Queued]
    result: Part
    sharing: tuple[int, ...]
    tensors: tuple[tuple[int, tuple[View, Device], ViewDescriptor], ...]
    told: list[Told]
    _slots: dict[int, int]
    _storages: dict[int, tuple[int, type[Scalar]]]

    def __init__(self, values: tuple[Keyword, ...], keys: tuple[str, ...]) -> None:
        self.values, self.keys, self.count, self.spoiled, self.context = values, keys, len(values), False, Context.now()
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

    def _place(self, tensor: Tensor) -> int | None:
        """The slot of `tensor`, its own or a new one for a view of a slot's storage.

        None for a tensor the call was not given and did not make, which a replay passes as it is.
        """
        if (slot := self._slots.get(id(tensor))) is not None:
            return slot
        if (found := self._storages.get(tensor._storage_id)) is None:
            return None
        base, dtype = found
        self.spoiled |= tensor.dtype is not dtype  # `_alias` views a storage in its own type, not reinterpreted
        self.made.append(Viewed(base, tensor.view))
        return self._slot(tensor)

    def _read_told(self) -> None:
        """Read each allocation and held launch in the order the runtime told them."""
        for told in self.told:
            match told:
                case (HeldLaunch() as hot, operands):
                    fills = tuple(
                        (at, slot)
                        for at, operand in enumerate(operands)
                        if isinstance(operand, Tensor) and (slot := self._place(operand)) is not None
                    )
                    filled = dict(fills)
                    template = tuple(0 if at in filled else operand for at, operand in enumerate(operands))
                    self.queued.append(Queued(hot, template, fills))
                case (tensor, dtype, shape):
                    self.made.append(Empty(tensor.device, dtype, shape, tensor.device._maker(dtype, *shape)))
                    self._slot(tensor)

    def _read_values(self) -> bool:
        """Read the call's values, False when a struct or a partial holds a tensor a replay could not match.

        Each tensor's view and slot are kept, and every other value; `inputs` places each slot of the call's own among
        its tensors.
        """
        found = [(at, value) for at, value in enumerate(self.values) if isinstance(value, Tensor)]
        self.others = tuple((at, value) for at, value in enumerate(self.values) if not isinstance(value, Tensor))
        if any(holds_device_values(value) or tensors_partial(value) for _, value in self.others):
            return False
        self.tensors = tuple((at, (view_key(tensor), tensor.device), tensor.view) for at, tensor in found)
        inputs: list[int] = []
        for at, (_, tensor) in enumerate(found):
            if id(tensor) not in self._slots:
                inputs.append(at)
                self._slot(tensor)
        self.inputs, self.sharing = tuple(inputs), sharing(tensor for _, tensor in found)
        return True

    def _slot(self, tensor: Tensor) -> int:
        slot = self._slots[id(tensor)] = len(self._slots)
        self._storages.setdefault(tensor._storage_id, (slot, tensor.dtype))
        return slot

    def allocated(self, tensor: Tensor, dtype: type[Scalar] | Selector, shape: tuple[int, ...]) -> None:
        self.told.append((tensor, dtype, shape))

    def launched(self, hot: HeldLaunch, operands: tuple[HostArgument, ...]) -> None:
        self.spoiled |= not hot.replayable
        self.told.append((hot, operands))

    def read(self, result: Returned, queued: int) -> bool:
        """Read the told work against the call's values and result, False for a call a replay cannot repeat.

        `queued` counts the launches the call queued, held or not. The recording keeps none of the call's tensors after.
        """
        held = sum(isinstance(told[0], HeldLaunch) for told in self.told)
        if self.spoiled or held == 0 or held != queued or not self._read_values():
            return False
        self._read_told()
        part = self._part(result)
        self.values, self.told, self._slots, self._storages = (), [], {}, {}
        if part is None or self.spoiled:
            return False
        self.result = part
        return True

    def same(self, other: Recording) -> bool:
        """Whether `other` recorded the same work for the same views and values."""
        return (
            self.keys == other.keys
            and [(at, held) for at, held, _ in self.tensors] == [(at, held) for at, held, _ in other.tensors]
            and [at for at, _ in self.others] == [at for at, _ in other.others]
            and all(
                matches_kept(mine, theirs) for (_, mine), (_, theirs) in zip(self.others, other.others, strict=True)
            )
            and (self.inputs, self.sharing) == (other.inputs, other.sharing)
            and len(self.made) == len(other.made)
            and all(mine.same(theirs) for mine, theirs in zip(self.made, other.made, strict=True))
            and len(self.queued) == len(other.queued)
            and all(mine.same(theirs) for mine, theirs in zip(self.queued, other.queued, strict=True))
            and self.result.same(other.result)
        )

    def spoil(self) -> None:
        self.spoiled = True


@dataclass(frozen=True, slots=True)
class Split:
    """A replay in its parts: `match` places the call's tensors among the recording's, `current` checks the call's
    context, `allocate` makes the call's tensors, `queue` builds each launch's operands of such tensors, checks and
    queues them, and `launches` holds each launch to one such set."""

    match: Callable[[], list[Tensor] | None]
    current: Callable[[], bool]
    allocate: Callable[[], list[Tensor]]
    queue: Callable[[Sequence[Tensor]], bool]
    launches: tuple[tuple[HeldLaunch, tuple[HostArgument, ...]], ...]


class HeldCall:
    """A recording that a later call of the same views, values and context replays: it allocates and views its
    tensors, then queues each launch held to them once every launch takes them (`HeldLaunch.takes`)."""

    __slots__ = (
        "_context",
        "_count",
        "_inputs",
        "_keys",
        "_lean",
        "_made",
        "_others",
        "_places",
        "_queued",
        "_result",
        "_sharing",
    )

    def __call__(self, values: Sequence[Keyword], keys: tuple[str, ...]) -> Returned | Absent:
        """The result of replaying the recording for a call of `values` under the keywords `keys`, or ABSENT."""
        placed = self._placed(values, keys)
        if placed is None or receipts.session() is not None or not self._current():
            return Absent.ABSENT
        tensors = self._allocated(placed)
        return self._result.built(tensors) if self._queue(tensors) else Absent.ABSENT

    def __init__(self, recording: Recording) -> None:
        self._count, self._keys, self._inputs = recording.count, recording.keys, recording.inputs
        self._context = recording.context
        self._places, self._others, self._sharing = recording.tensors, recording.others, recording.sharing
        self._made, self._queued, self._result = tuple(recording.made), tuple(recording.queued), recording.result
        self._lean = self._unviewed(recording)

    def _allocated(self, placed: Sequence[Tensor]) -> list[Tensor]:
        """The call's own tensors, then each tensor the recording allocates or views, but a view only launches that read
        storages take (`_unviewed`), unless a launch profiler's session runs: it queues a kernel's launch through the
        prepared start, which reads each operand's view."""
        tensors = [placed[at] for at in self._inputs]
        for made in self._made if profiling.session is not None else self._lean:
            tensors.append(made.made(tensors))
        return tensors

    def _unviewed(self, recording: Recording) -> tuple[Made | Alias, ...]:
        """The recording's allocations and views, each view an `Alias` of its base where only launches that read
        storages take it and it starts at its base's first byte: the call's own tensors start where the recorded ones
        did, and an allocation at its storage's first byte. A view the result or another view reads is made."""
        starts = [recording.tensors[at][2].byte_offset for at in self._inputs]
        starts += [made.view.byte_offset if isinstance(made, Viewed) else 0 for made in self._made]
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

    def _current(self) -> bool:
        """Whether the call's context is the recorded call's (`Context`): each launch held then was current in the
        context the body made of it, in a device scope or stream it opened, which the replay, run outside the body, does
        not open."""
        return self._context.current()

    def _queue(self, tensors: Sequence[Tensor]) -> bool:
        """Queue each launch held to its operands among `tensors`, False when a launch does not take them, before any
        is held to them. Plain loops, as a kernel's held launch's own match (`Hot`)."""
        held = [(queued.hot, queued.operands(tensors)) for queued in self._queued]
        for hot, operands in held:
            if not hot.takes(operands):
                return False
        for hot, operands in held:
            hot.replay(operands)
        return True

    def _known(self, values: Sequence[Keyword]) -> bool:
        """Whether the call's values that are not tensors match the recorded call's: at once when each is the very
        object, else by comparing (`_rematched`)."""
        for at, held in self._others:
            if values[at] is not held:
                return self._rematched(values)
        return True

    def _placed(self, values: Sequence[Keyword], keys: tuple[str, ...]) -> list[Tensor] | None:
        """The tensors of `values` when all values match the recorded call's, storage shared alike."""
        if len(values) != self._count or keys != self._keys or not self._known(values):
            return None
        placed: list[Tensor] = []
        for at, held, seen in self._places:
            if not same_view(value := values[at], held, seen):
                return None
            placed.append(value)
        return placed if len(placed) < 2 or sharing(placed) == self._sharing else None

    def _rematched(self, values: Sequence[Keyword]) -> bool:
        """Whether the call's values that are not tensors match the recorded call's by comparison.

        Those that match, a `partial` made again, then take the recorded ones' places: the next call of the same
        objects matches by identity, as a hot launch holds the values of the call it took."""
        if not all(matches_kept(held, values[at]) for at, held in self._others):
            return False
        self._others = tuple((at, values[at]) for at, _ in self._others)
        return True

    def split(self, values: Sequence[Keyword], keys: tuple[str, ...]) -> Split | None:
        """The replay of a call of `values` in its parts, which `krn.profile.ladder` times apart; None for a call it
        does not replay."""
        if (placed := self._placed(values, keys)) is None:
            return None
        tensors = self._allocated(placed)
        return Split(
            partial(self._placed, values, keys),
            self._current,
            partial(self._allocated, placed),
            self._queue,
            tuple((each.hot, each.operands(tensors)) for each in self._queued),
        )


class Held[R: Returned]:
    """A library function held for its repeats: see the module."""

    def __call__(self, *args: Keyword, **kwargs: Keyword) -> R:
        if active.get() is not None:  # an outer held call records the work of this one
            return self._function(*args, **kwargs)
        values, keys = (*args, *kwargs.values()) if kwargs else args, tuple(kwargs)
        for call in self._calls:
            if (result := call(values, keys)) is not Absent.ABSENT:
                if call is not self._calls[0]:
                    self._lead(call)
                return cast("R", result)  # a replay builds anew what the recorded call returned, an R
        if self._rest:  # the calls before did work no replay repeats
            self._rest -= 1
            return self._function(*args, **kwargs)
        return self._recorded(values, keys, args, kwargs)

    def __init__(self, function: Callable[..., R]) -> None:
        self._function, self._name = function, getattr(function, "__qualname__", function)
        self._calls: tuple[HeldCall, ...] = ()
        self._last: Recording | None = None
        self._misses = self._rest = 0
        update_wrapper(self, function)

    def _keep(self, recording: Recording | None) -> None:
        """Hold `recording` if the call before recorded the same work.

        A call no replay repeats is None, and `MISSES` of them in a row run the next `REST` calls unrecorded."""
        self._misses = 0 if recording is not None else self._misses + 1
        if self._misses == MISSES:
            self._misses, self._rest = 0, REST
        if recording is not None and (last := self._last) is not None and recording.same(last):
            self._calls, self._last = (HeldCall(recording), *self._calls)[:RECENT], None
            log.info("%s holds a call: later calls of its views and context replay its work", self._name)
        else:
            self._last = recording

    def _lead(self, call: HeldCall) -> None:
        """Put first a recording that answered a call, as one made for the call would be.

        A call asks the recordings in order, and each that refuses compared the call's values first: a cell whose
        tensors an older recording takes paid the newer ones' refusals at every call (layer norm of one float32
        value after the cells of three other types, 24.2 us against 12.5 on Grace)."""
        self._calls = (call, *(other for other in self._calls if other is not call))

    def _recorded(
        self, values: tuple[Keyword, ...], keys: tuple[str, ...], args: tuple[Keyword, ...], kwargs: dict[str, Keyword]
    ) -> R:
        """The body's result for `args` and `kwargs`, run with a recording of its work, which `_keep` takes."""
        recording, start = Recording(values, keys), launches()
        token = active.set(recording)
        try:
            returned = self._function(*args, **kwargs)
        finally:
            active.reset(token)
        self._keep(recording if recording.read(returned, launches() - start) else None)
        return returned


def held[**P, R: Returned](function: Callable[P, R]) -> Callable[P, R]:
    """`function` held for its repeats (`Held`)."""
    return cast("Callable[P, R]", Held(function))  # a ParamSpec decorator's return: Held passes its arguments on


def _slots(part: Part) -> Iterator[int]:
    """The slots a result is built from."""
    match part:
        case Slot(slot=slot):
            yield slot
        case Parts(parts=parts):
            for each in parts:
                yield from _slots(each)


def _view_of(view: ViewDescriptor) -> Hashable:
    return view.shape, view.byte_strides, view.dtype, view.device, view.byte_offset
