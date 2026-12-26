"""The activity records cupti-python hands its buffer callback, typed by the fields krn reads.

The callback passes them untyped, and a record carries only its own kind's fields at runtime, so RawActivity is the
superset that reaches a kind-specific reader without a cast.
"""

class TimedActivity:
    """The fields every activity record carries: its CUPTI kind and device-clock window.

    `name`, `cbid` and `correlation_id` are absent on some kinds, so collectors read them with `getattr`.
    """

    kind: int
    start: int
    end: int

class KernelActivity(TimedActivity):
    """A CONCURRENT_KERNEL record: launch shape plus the device-clock window."""

    name: str
    grid_x: int
    grid_y: int
    grid_z: int
    block_x: int
    block_y: int
    block_z: int
    static_shared_memory: int
    dynamic_shared_memory: int
    registers_per_thread: int

class MemcpyActivity(TimedActivity):
    """A MEMCPY record: its direction code (`bytes` is read with `getattr`)."""

    copy_kind: int

class MemsetActivity(TimedActivity):
    """A MEMSET record: the value written and the bytes it covered."""

    value: int
    bytes: int

class RawActivity(KernelActivity, MemcpyActivity, MemsetActivity):
    """The opaque CUPTI record before kind dispatch; only the subset valid for its runtime `kind` is meaningful.

    `external_id` is the krn launch span an external correlation record names, on that record's kind only.
    """

    external_id: int
