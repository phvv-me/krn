"""The device record of one raised error, a krn._internals.records envelope, and the buffer holding a launch's records.

A buffer is the transport header (observed, flags, capacity) then `capacity` records, laid out as transport.py states.
Only the retained records are decoded; the header's counts say how many failures were counted beyond them.
"""

from collections.abc import Sequence
from functools import cached_property
from typing import Self

import numpy as np

from krn._internals.dataclass import value
from krn.runtime.settings import current_settings

from .._internals.records import (
    CAUSE_TRUNCATED,
    Envelope,
    RecordFormatError,
    RecordKind,
    Scalar,
    envelope_dtype,
    slot_value,
    slot_word,
)
from .counts import FailureCounts
from .sites import ErrorSiteTable, RaiseSite
from .transport import CAPACITY, FLAGS, HEADER_BYTES, OBSERVED, buffer_bytes, record_bytes


@value
class ErrorEvent:
    """One decoded record: the raise site, the class id, the thread's coordinates and values, and what it chained.

    item is the logical index of the innermost strided loop, None outside one. flags holds the chain bits of the
    envelope. cause is the exception this one was raised from, when it chains one.
    """

    site: RaiseSite
    class_id: int
    block: int
    thread: int
    values: tuple[Scalar, ...]
    item: int | None = None
    flags: int = 0
    cause: ErrorEvent | None = None


def encode_error(
    site: RaiseSite,
    *,
    block: int,
    thread: int,
    values: Sequence[Scalar],
    slots: int,
    item: int | None = None,
    cause: ErrorEvent | None = None,
    flags: int = 0,
) -> np.ndarray:
    """A one-record array of the error site raised in block and thread with these values, chaining `cause` when given.

    The cause's own cause is not stored: the record sets CAUSE_TRUNCATED instead.
    """
    words = _words(site, values)
    if cause is not None:
        words += _words(cause.site, cause.values)
    truncated = CAUSE_TRUNCATED if cause is not None and cause.cause is not None else 0
    envelope = Envelope(
        kind=RecordKind.ERROR,
        site=site.id,
        class_id=site.class_id,
        flags=flags | truncated,
        cause_class=None if cause is None else cause.class_id,
        cause_site=0 if cause is None else cause.site.id,
        block=block,
        thread=thread,
        item=item,
        words=words,
    )
    return envelope.to_row(slots)


def decode_error(record: np.void, sites: ErrorSiteTable) -> ErrorEvent:
    """The event a device record stands for, its values and cause read as their sites' kinds say."""
    envelope = Envelope.from_row(record)
    if envelope.kind is not RecordKind.ERROR:
        raise RecordFormatError("an error record was expected, but the record is a log record")
    if envelope.class_id is None:
        raise RecordFormatError("an error record names no class")
    site = sites[envelope.site]
    head = len(site.kinds)
    cause = None
    if envelope.cause_class is not None:
        cause_site = sites[envelope.cause_site]
        cause = _event(
            cause_site,
            class_id=envelope.cause_class,
            words=envelope.words[head : head + len(cause_site.kinds)],
            block=envelope.block,
            thread=envelope.thread,
            item=envelope.item,
        )
    return _event(
        site,
        class_id=envelope.class_id,
        words=envelope.words[:head],
        block=envelope.block,
        thread=envelope.thread,
        item=envelope.item,
        flags=envelope.flags,
        cause=cause,
    )


@value
class ErrorBuffer:
    """The device buffer of one launch: the transport header, then `capacity` records of `slots` argument words.

    The device counts every failure. A count past capacity is kept as the number dropped, never silently lost.
    """

    capacity: int
    slots: int

    @cached_property
    def nbytes(self) -> int:
        """The bytes of the buffer, header included."""
        return buffer_bytes(self.capacity, self.slots)

    @classmethod
    def from_settings(cls, slots: int) -> Self:
        """The buffer a launch gets under the current `errors` settings."""
        return cls(capacity=current_settings().errors.capacity, slots=slots)

    @classmethod
    def of(cls, memory: np.ndarray, slots: int) -> Self:
        """The buffer a device wrote into `memory`, its capacity read from the header."""
        return cls(capacity=_header(memory)[2], slots=slots)

    def zeros(self) -> np.ndarray:
        """A buffer with no failures counted and its capacity word written, as a backend allocates it."""
        return self.reset(np.zeros(self.nbytes, dtype=np.uint8))

    def reset(self, memory: np.ndarray) -> np.ndarray:
        """Reset a used buffer's header to `zeros()` in place. Its records stay: a read takes only the counted ones."""
        memory[:HEADER_BYTES] = 0
        memory[CAPACITY : CAPACITY + 4] = np.array([self.capacity], dtype="<u4").view(np.uint8)
        return memory

    def fill(self, events: Sequence[ErrorEvent]) -> np.ndarray:
        """A buffer holding these failures as a device leaves it: the first `capacity` records, and the count of all."""
        memory = self.zeros()
        memory[OBSERVED : OBSERVED + 4] = np.array([len(events)], dtype="<u4").view(np.uint8)
        size = record_bytes(self.slots)
        for index, event in enumerate(events[: self.capacity]):
            row = encode_error(
                event.site,
                block=event.block,
                thread=event.thread,
                values=event.values,
                slots=self.slots,
                item=event.item,
                cause=event.cause,
                flags=event.flags,
            )
            memory[HEADER_BYTES + index * size : HEADER_BYTES + (index + 1) * size] = row.view(np.uint8).reshape(-1)
        return memory

    def read(self, memory: np.ndarray, sites: ErrorSiteTable) -> tuple[tuple[ErrorEvent, ...], FailureCounts]:
        """The records the launch kept, decoded, and the counts of its failures from the header."""
        observed, flags, capacity = _header(memory)
        if memory.nbytes < self.nbytes or capacity > self.capacity:
            raise RecordFormatError(
                f"the buffer's header holds {capacity} records, more than the {self.capacity} this buffer has room for"
            )
        counts = FailureCounts.from_header(observed, flags, capacity)
        rows = np.frombuffer(memory, dtype=envelope_dtype(self.slots), count=counts.retained, offset=HEADER_BYTES)
        return tuple(decode_error(row, sites) for row in rows), counts


def _words(site: RaiseSite, values: Sequence[Scalar]) -> tuple[int, ...]:
    return tuple(slot_word(kind, value) for kind, value in zip(site.kinds, values, strict=True))


def _event(
    site: RaiseSite,
    *,
    class_id: int,
    words: tuple[int, ...],
    block: int,
    thread: int,
    item: int | None,
    flags: int = 0,
    cause: ErrorEvent | None = None,
) -> ErrorEvent:
    values = tuple(slot_value(kind, word) for kind, word in zip(site.kinds, words, strict=True))
    return ErrorEvent(
        site=site,
        class_id=class_id,
        block=block,
        thread=thread,
        values=values,
        item=item,
        flags=flags,
        cause=cause,
    )


def _header(memory: np.ndarray) -> tuple[int, int, int]:
    """The observed count, the flags and the capacity words of a buffer's header."""
    words = np.frombuffer(memory, dtype="<u4", count=HEADER_BYTES // 4)
    return int(words[OBSERVED // 4]), int(words[FLAGS // 4]), int(words[CAPACITY // 4])
