"""A failed driver or compiler call, keeping the status number, the entry point that returned it and the
driver's log."""

from .log import DriverLog, LogState

STICKY_STATUSES = frozenset(
    {
        700,  # CUDA_ERROR_ILLEGAL_ADDRESS
        702,  # CUDA_ERROR_LAUNCH_TIMEOUT
        710,  # CUDA_ERROR_ASSERT
        714,  # CUDA_ERROR_HARDWARE_STACK_ERROR
        715,  # CUDA_ERROR_ILLEGAL_INSTRUCTION
        716,  # CUDA_ERROR_MISALIGNED_ADDRESS
        719,  # CUDA_ERROR_LAUNCH_FAILED
    }
)  # the statuses after which the context of the process is unusable for every later call


class CUDAError(RuntimeError):
    """A call returned a status other than success. `status` is its number, `call` the entry point and kernel it came
    from, and `log` what the driver's error log held when it was read, which says why when it is not complete."""

    def __init__(
        self, message: str, *, status: int | None = None, call: str = "", log: DriverLog | None = None
    ) -> None:
        super().__init__(message)
        self.status, self.call, self.log = status, call, log

    @property
    def sticky(self) -> bool:
        """Whether the status leaves the process's CUDA context unusable, so the rest of the process fails with it."""
        return self.status in STICKY_STATUSES

    @classmethod
    def of(cls, status: int, call: str, name: str, text: str, log: DriverLog | None = None) -> CUDAError:
        """The error of `call` returning `status`, with the driver's name and text and its log in the message."""
        message = f"{call} returned {status} ({name}): {text}"
        if log is not None and log.state in (LogState.COMPLETE, LogState.TRUNCATED) and log.text:
            message += f"\n{log.text.rstrip()}"
        if log is not None and log.state is not LogState.COMPLETE:
            message += f"\ndriver log {log.state}: {log.detail}"
        return cls(message, status=status, call=call, log=log)
