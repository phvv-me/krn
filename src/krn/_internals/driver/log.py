from enum import StrEnum, auto
from types import ModuleType

from ..dataclass import value

ENTRY_POINT = "cuLogsDumpToMemory"
CAPACITY = 25_600
NOT_FOUND, NOT_SUPPORTED, INVALID_VALUE = 500, 801, 1
TRUNCATION_WORD = "truncated"


class LogState(StrEnum):
    COMPLETE = auto()
    UNAVAILABLE = auto()
    FAILED = auto()
    TRUNCATED = auto()


@value
class DriverLog:
    """What the driver's error log held when it was read: its text, and the reason it is not complete otherwise."""

    state: LogState
    text: str = ""
    detail: str = ""


def read_log(driver: ModuleType, capacity: int = CAPACITY) -> DriverLog:
    """The retained entries of the driver's log, dumped into a buffer of `capacity` bytes, or why they are not.

    The bindings are probed for the entry point before it is called, so a driver without it is reported, not guessed.
    """
    if not hasattr(driver, ENTRY_POINT):
        return DriverLog(state=LogState.UNAVAILABLE, detail=f"cuda-bindings has no {ENTRY_POINT}")
    try:
        status, text = _dump(driver, capacity)
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        return DriverLog(state=LogState.UNAVAILABLE, detail=f"{ENTRY_POINT} could not be called: {error}")
    if status in (NOT_FOUND, NOT_SUPPORTED):
        return DriverLog(state=LogState.UNAVAILABLE, detail=f"{ENTRY_POINT} returned {status}")
    if status == INVALID_VALUE:
        return DriverLog(state=LogState.TRUNCATED, detail=f"a buffer of {capacity} bytes holds no retained entry")
    if status:
        return DriverLog(state=LogState.FAILED, detail=f"{ENTRY_POINT} returned {status}")
    first, _, _ = text.partition("\n")
    if TRUNCATION_WORD in first.lower():
        return DriverLog(state=LogState.TRUNCATED, text=text, detail=f"a buffer of {capacity} bytes")
    return DriverLog(state=LogState.COMPLETE, text=text)


def _dump(driver: ModuleType, capacity: int) -> tuple[int, str]:
    """`cuLogsDumpToMemory` with a NULL iterator, which dumps every retained entry: the status and the text written.

    The argument shape follows the C prototype (iterator, buffer, size in and out, flags) as cuda-bindings maps it. That
    mapping is not checked on a machine without a CUDA driver, so the first run on one confirms it.
    """
    buffer = bytearray(capacity)
    status, _, size = driver.cuLogsDumpToMemory(None, buffer, capacity, 0)
    return int(status), bytes(buffer[:size]).decode(errors="replace")


__all__ = [
    "CAPACITY",
    "ENTRY_POINT",
    "INVALID_VALUE",
    "NOT_FOUND",
    "NOT_SUPPORTED",
    "DriverLog",
    "LogState",
    "read_log",
]
