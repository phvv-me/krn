"""The check every driver call the core adapters make passes through."""

from cuda.bindings import driver as cu

from ..driver import CUDAError, read_log


def check(status: cu.CUresult, call: str) -> None:
    """Raise a CUDAError naming `call`, its status and the driver's text, with the driver's log attached, unless the
    status is success."""
    if status:
        _, name = cu.cuGetErrorName(status)
        _, text = cu.cuGetErrorString(status)
        raise CUDAError.of(int(status), call, (name or b"?").decode(), (text or b"unknown").decode(), read_log(cu))
