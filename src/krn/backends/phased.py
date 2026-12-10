from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from .pinned import Pinned
from .prepared import Prepared
from .staged import Staged

if TYPE_CHECKING:
    from ..runtime.api import Event, HostArgument, Stream

type Workspaces = Callable[[Stream], tuple[tuple[HostArgument, ...], ...]]


class Phased(Staged):
    """The encoded launches of a plan's phases, queued in order on one stream: each takes the call's arguments, then
    its workspaces. `workspaces` gives the buffers of each phase on a stream, which every stream keeps for itself, so
    two streams never write one buffer."""

    def __init__(self, phases: tuple[Staged, ...], workspaces: Workspaces, stream: Stream) -> None:
        self.phases, self.workspaces, self.stream = phases, workspaces, stream

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        phases = self.phases if stream is self.stream else self._on(stream, arguments)
        for phase, buffers in zip(phases, self.workspaces(stream), strict=True):
            phase.start(stream, (*arguments, *buffers))

    def submit(self, stream: Stream, arguments: Sequence[HostArgument]) -> Event:
        self.start(stream, arguments)
        return stream.record()

    def prepare(self) -> Prepared | None:
        prepared = [phase.prepare() for phase in self.phases]
        return None if None in prepared else PreparedPhases(tuple(filter(None, prepared)), self.workspaces)

    def rebound(self, arguments: Sequence[HostArgument]) -> Staged:
        return Phased(self._on(self.stream, arguments), self.workspaces, self.stream)

    def _on(self, stream: Stream, arguments: Sequence[HostArgument]) -> tuple[Staged, ...]:
        """The phases encoded for `arguments` and the workspaces of `stream`."""
        held = self.workspaces(stream)
        return tuple(phase.rebound((*arguments, *buffers)) for phase, buffers in zip(self.phases, held, strict=True))


class PreparedPhases(Prepared):
    """The prepared launches of a plan's phases: each start writes the call's tensors and the stream's workspaces."""

    def __init__(self, phases: tuple[Prepared, ...], workspaces: Workspaces) -> None:
        self.phases, self.workspaces = phases, workspaces
        self.fails = any(phase.fails for phase in phases)

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        for phase, buffers in zip(self.phases, self.workspaces(stream), strict=True):
            phase.start(stream, (*arguments, *buffers))

    def pin(self, stream: Stream, arguments: Sequence[HostArgument]) -> Pinned | None:
        """The phases held to `arguments` and to the workspaces `stream` has now, queued in order by one call."""
        held = self.workspaces(stream)
        pinned = [phase.pin(stream, (*arguments, *buffers)) for phase, buffers in zip(self.phases, held, strict=True)]
        if None in pinned:
            return None
        return PinnedPhases(tuple(zip(filter(None, pinned), held, strict=True)))


class PinnedPhases(Pinned):
    """The pinned launches of a plan's phases, each with the workspaces it was pinned to, which it keeps."""

    __slots__ = ("_phases",)

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        for pinned, buffers in self._phases:
            pinned((*arguments, *buffers))

    def __init__(self, phases: tuple[tuple[Pinned, tuple[HostArgument, ...]], ...]) -> None:
        self._phases = phases

    def hold(self, arguments: Sequence[HostArgument]) -> None:
        for pinned, buffers in self._phases:
            pinned.hold((*arguments, *buffers))

    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        return all(pinned.takes((*arguments, *buffers)) for pinned, buffers in self._phases)
