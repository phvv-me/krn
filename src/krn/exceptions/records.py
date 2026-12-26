from functools import cached_property
from typing import Self

import numpy as np

from .._internals.dataclass import value
from .._internals.records import Envelope, Scalar, envelope_dtype, slot_value
from .sites import ErrorSiteTable, RaiseSite
from .transport import CAPACITY, COUNTER_MAX, FLAG_SATURATED, FLAGS, HEADER_BYTES, OBSERVED, buffer_bytes


@value
class ErrorEvent:
    """One decoded record: the raise site, the class id, the thread's coordinates and the values of the raise."""

    site: RaiseSite
    class_id: int
    block: int
    thread: int
    values: tuple[Scalar, ...]
    item: int | None = None


@value
class ErrorBuffer:
    """The device buffer of one launch: the transport header, then `capacity` records of `slots` argument words."""

    capacity: int
    slots: int

    @cached_property
    def nbytes(self) -> int:
        """The bytes of the buffer, header included."""
        return buffer_bytes(self.capacity, self.slots)

    @classmethod
    def of(cls, memory: np.ndarray, slots: int) -> Self:
        """The buffer a device wrote into `memory`, its capacity read from the header."""
        return cls(capacity=_word(memory, CAPACITY), slots=slots)

    def zeros(self) -> np.ndarray:
        """A buffer with no failures counted and its capacity word written, as a backend allocates it."""
        return self.reset(np.zeros(self.nbytes, dtype=np.uint8))

    def reset(self, memory: np.ndarray) -> np.ndarray:
        """Reset a used buffer's header to `zeros()` in place. Its records stay: a read takes only the counted ones."""
        memory[:HEADER_BYTES] = 0
        memory[CAPACITY : CAPACITY + 4] = np.array([self.capacity], dtype="<u4").view(np.uint8)
        return memory

    def read(self, memory: np.ndarray, sites: ErrorSiteTable) -> tuple[tuple[ErrorEvent, ...], int]:
        """The records the launch kept, and how many of its failures found no room."""
        observed = COUNTER_MAX if _word(memory, FLAGS) & FLAG_SATURATED else _word(memory, OBSERVED)
        retained = min(observed, self.capacity)
        rows = np.frombuffer(memory, dtype=envelope_dtype(self.slots), count=retained, offset=HEADER_BYTES)
        return tuple(_event(Envelope.from_row(row), sites) for row in rows), observed - retained


def _event(envelope: Envelope, sites: ErrorSiteTable) -> ErrorEvent:
    """The event a device record stands for, its values read as its site's kinds say."""
    site = sites[envelope.site]
    return ErrorEvent(
        site=site,
        class_id=site.class_id,
        block=envelope.block,
        thread=envelope.thread,
        values=tuple(slot_value(kind, word) for kind, word in zip(site.kinds, envelope.words, strict=False)),
        item=envelope.item,
    )


def _word(memory: np.ndarray, offset: int) -> int:
    return int(np.frombuffer(memory, dtype="<u4", count=1, offset=offset)[0])
