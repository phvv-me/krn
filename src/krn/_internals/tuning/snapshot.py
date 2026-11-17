"""The private buffers a replay writes: one per copy of a `Replay`, filled from the call's own tensors once the
producers have finished.

Each alias is copied from its own tensor to its offset in the copy, so tensors that overlapped in the call still
overlap, at the same distance, in the copy. Only the copies are ever written, so a replay cannot change what the
application reads.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Self

from krn._internals.dataclass import value
from krn.types.numbers.integer import u8

from .replay import Replay

if TYPE_CHECKING:
    from krn.frontend.memory import Tensor
    from krn.runtime.api import Device, Event


@value
class Snapshot:
    """The buffers of one replay, in the order of `Replay.copies`, and the event that says every byte copy has landed.
    A candidate runs on these buffers only after `ready` resolves."""

    buffers: tuple[Tensor, ...]
    ready: Event

    @classmethod
    def take(cls, device: Device, replay: Replay, tensors: Mapping[str, Tensor], after: Event) -> Self:
        """Allocate each copy and copy its aliases into it, one copy after the other, starting once `after` resolves."""
        buffers = tuple(device._empty(u8, copy.high - copy.low) for copy in replay.copies)
        ready = after
        for copy, buffer in zip(replay.copies, buffers, strict=True):
            for alias in copy.tensors:
                ready = device.copy_bytes(
                    buffer, tensors[alias.name], alias.nbytes, after=ready, destination_offset=alias.offset
                )
        return cls(buffers=buffers, ready=ready)
