from collections.abc import Callable, Sequence
from operator import itemgetter
from typing import TYPE_CHECKING

from .pinned import Pinned
from .prepared import Prepared
from .staged import Staged

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from ..runtime.api import HostArgument, Stream

type Turn = AbstractContextManager[bool | None]
type Values = tuple[HostArgument, ...]
type Buffers = Callable[[Stream], Values]
type Take = Callable[[Values], Values]


def taking(places: Sequence[int]) -> Take:
    """What gives a launch its own values, by their places among all those of a plan."""
    if len(places) == 1:
        (place,) = places
        return lambda values: (values[place],)
    return itemgetter(*places)


class Phased(Staged):
    """The encoded launches of a plan, queued in order on one stream.

    Each takes its own among the call's arguments and the buffers that the plan keeps. `buffers` gives those of a
    stream, which every stream keeps for itself, so two streams never write one buffer. `turn` lets one call at a time
    queue its launches, so that no other call's stand between two that share a buffer."""

    def __init__(self, phases: tuple[tuple[Staged, Take], ...], buffers: Buffers, stream: Stream, turn: Turn) -> None:
        self.phases, self.buffers, self.stream, self.turn = phases, buffers, stream, turn
        self.held = buffers(stream)

    def _on(self, stream: Stream, arguments: Sequence[HostArgument]) -> Phased:
        """The launches encoded for `arguments` and the buffers of `stream`."""
        values = (*arguments, *self.buffers(stream))
        phases = tuple((phase.rebound(take(values)), take) for phase, take in self.phases)
        return Phased(phases, self.buffers, stream, self.turn)

    def prepare(self) -> Prepared | None:
        prepared = [(phase.prepare(), take) for phase, take in self.phases]
        found = tuple((phase, take) for phase, take in prepared if phase is not None)
        return PreparedPhases(found, self.buffers, self.turn) if len(found) == len(prepared) else None

    def rebound(self, arguments: Sequence[HostArgument]) -> Staged:
        return self._on(self.stream, arguments)

    def released(self) -> Staged:
        phases = tuple((phase.released(), take) for phase, take in self.phases)
        return Phased(phases, self.buffers, self.stream, self.turn)

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        if stream is not self.stream:
            self._on(stream, arguments).start(stream, arguments)
            return
        values = (*arguments, *self.held)
        with self.turn:
            for phase, take in self.phases:
                phase.start(stream, take(values))


class PreparedPhases(Prepared):
    """The prepared launches of a plan: each start writes the call's tensors and the stream's buffers."""

    def __init__(self, phases: tuple[tuple[Prepared, Take], ...], buffers: Buffers, turn: Turn) -> None:
        self.phases, self.buffers, self.turn = phases, buffers, turn
        self.fails = any(phase.fails for phase, _ in phases)

    def pin(self, stream: Stream, arguments: Sequence[HostArgument]) -> Pinned | None:
        """The launches held to `arguments` and to the buffers `stream` has now, queued in order by one call."""
        held = self.buffers(stream)
        values = (*arguments, *held)
        pinned = [(phase.pin(stream, take(values)), take) for phase, take in self.phases]
        found = tuple((phase, take) for phase, take in pinned if phase is not None)
        return PinnedPhases(found, held, self.turn) if len(found) == len(pinned) else None

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        values = (*arguments, *self.buffers(stream))
        with self.turn:
            for phase, take in self.phases:
                phase.start(stream, take(values))


class PinnedPhases(Pinned):
    """The pinned launches of a plan and the buffers they were pinned to, which it keeps."""

    __slots__ = ("_held", "_phases", "_turn")

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        values = (*arguments, *self._held)
        with self._turn:
            for pinned, take in self._phases:
                pinned(take(values))

    def __init__(self, phases: tuple[tuple[Pinned, Take], ...], held: Values, turn: Turn) -> None:
        self._phases, self._held, self._turn = phases, held, turn

    def hold(self, arguments: Sequence[HostArgument]) -> None:
        values = (*arguments, *self._held)
        for pinned, take in self._phases:
            pinned.hold(take(values))

    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        values = (*arguments, *self._held)
        return all(pinned.takes(take(values)) for pinned, take in self._phases)
