"""The cupti-python functions krn calls.

The external correlation names follow the CUPTI reference (cuptiActivityPushExternalCorrelationId and its Pop); the
cupti-python wheel that carries them installs on Linux only, so a card run confirms them.
"""

from collections.abc import Callable, Sequence

from cupti.records import RawActivity

class ActivityKind:
    CONCURRENT_KERNEL: int
    EXTERNAL_CORRELATION: int
    MEMCPY: int
    MEMSET: int
    SYNCHRONIZATION: int
    OVERHEAD: int
    MEMORY: int
    JIT: int
    RUNTIME: int
    DRIVER: int
    MEMORY_POOL: int

class CallbackDomain:
    RUNTIME_API: int
    DRIVER_API: int

class ExternalCorrelationKind:
    CUSTOM0: int

class cuptiError(Exception):
    status: int

def activity_disable(kind: int) -> None: ...
def activity_enable(kind: int) -> None: ...
def activity_pop_external_correlation_id(kind: int) -> int: ...
def activity_push_external_correlation_id(kind: int, correlation_id: int) -> None: ...
def activity_flush_all(flag: int) -> None: ...
def activity_get_num_dropped_records(context: int, stream: int, pointer: int) -> None: ...
def activity_register_callbacks(
    requested: Callable[[], tuple[int, int]], completed: Callable[[Sequence[RawActivity]], None]
) -> None: ...
def get_device_id(context: int) -> int: ...
def get_context_id(context: int) -> int: ...
def get_stream_id_ex(context: int, stream: int, per_thread_stream: int) -> int: ...
def get_callback_name(domain: int, callback: int) -> str: ...
def get_timestamp() -> int: ...
