"""The device transport of a launch's failures: a header, then fixed record slots claimed by one 32-bit counter.

A failing lane claims a slot with an atomic add on the header's counter. A claim below the capacity writes its record
there, and the lane ends. A claim at or past the capacity stores nothing, so `observed` is the only evidence of it. The
claim that wraps the counter, the one returning COUNTER_MAX, sets FLAG_SATURATED, and the host reads `observed` as a
lower bound of COUNTER_MAX.

The buffer is HEADER_BYTES of little-endian u32 words, observed at OBSERVED, flags at FLAGS and capacity at CAPACITY,
with the word at byte 12 reserved and zero, then `capacity` records of record_bytes(slots) bytes each. Rejected
alternatives: one slot per lane (memory grows with the grid), a 64-bit append cursor (Metal has no 64-bit atomics),
device printf (Metal has none) and the public atomics API (M2).

Memory per launch, paid only by kernels with Kernel.errors:

| capacity              | slots               | record bytes | buffer bytes             |
| --------------------- | ------------------- | ------------ | ------------------------ |
| 256 (default)         | 8                   | 96           | 24,592                   |
| 1                     | 0                   | 32           | 48                       |
| 65,536 (MAX_CAPACITY) | 128 (2 * MAX_SLOTS) | 1,056        | 69,206,032, about 66 MiB |
"""

from krn.runtime.settings import MAX_CAPACITY, MAX_SLOTS

HEADER_BYTES = 16
OBSERVED = 0  # byte offset of the counter every failure claims from
FLAGS = 4  # byte offset of the flags word
CAPACITY = 8  # byte offset of the record capacity the buffer was built with
FLAG_SATURATED = 1
COUNTER_MAX = 2**32 - 1


def record_bytes(slots: int) -> int:
    """The bytes of one record: a 32-byte header, then `slots` 8-byte words."""
    return 32 + 8 * slots


def buffer_bytes(capacity: int, slots: int) -> int:
    """The bytes of a launch's error buffer: the header, then `capacity` records of `slots` words."""
    if not 0 < capacity <= MAX_CAPACITY:
        raise ValueError(f"errors.capacity must be a positive integer no larger than {MAX_CAPACITY}, not {capacity}")
    if not 0 <= slots <= 2 * MAX_SLOTS:
        raise ValueError(f"a record holds 0 to {2 * MAX_SLOTS} words, not {slots}: errors.slots bounds each exception")
    return HEADER_BYTES + capacity * record_bytes(slots)


def slots_for(kernel_has_handlers: bool, max_words: int) -> int:
    """The words of one record holding an exception of `max_words`; a handler that chains a cause doubles them."""
    return 2 * max_words if kernel_has_handlers else max_words
