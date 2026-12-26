from types import ModuleType

STICKY_STATUSES = frozenset({700, 702, 710, 714, 715, 716, 719})
LOG_BYTES = 25_600


class CUDAError(RuntimeError):
    """A call returned a status other than success, whose number is `status`."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def sticky(self) -> bool:
        """Whether the status leaves the process's CUDA context unusable, so the rest of the process fails with it."""
        return self.status in STICKY_STATUSES


def read_log(driver: ModuleType) -> str:
    """What the driver's error log retains, with a NULL iterator every entry; empty where a driver keeps none."""
    buffer = bytearray(LOG_BYTES)
    try:
        status, _, size = driver.cuLogsDumpToMemory(None, buffer, LOG_BYTES, 0)
    except AttributeError, RuntimeError:
        return ""
    return "" if status else bytes(buffer[:size]).decode(errors="replace").rstrip()
