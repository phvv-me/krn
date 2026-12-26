from cuda.bindings import driver as cu

from ..driver import CUDAError, read_log


def check(status: cu.CUresult, call: str) -> None:
    """Raise a CUDAError naming `call`, its status and the driver's text, with what the driver logged, unless the status
    is success."""
    if status:
        name, text = (found(status)[1] or b"unknown" for found in (cu.cuGetErrorName, cu.cuGetErrorString))
        said = f"{call} returned {int(status)} ({name.decode()}): {text.decode()}"
        raise CUDAError(f"{said}\n{read_log(cu)}".rstrip(), status=int(status))
