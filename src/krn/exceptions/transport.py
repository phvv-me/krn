from ..runtime.settings import MAX_CAPACITY, MAX_SLOTS

HEADER_BYTES = 16
OBSERVED = 0
FLAGS = 4
CAPACITY = 8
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
