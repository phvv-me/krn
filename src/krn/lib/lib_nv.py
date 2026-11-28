"""What the NVIDIA vendor adapters (`lib_cublaslt`, `lib_cusparse`) share.

Tensors and streams are read through the two open CUDA interfaces, `__cuda_array_interface__` and `__cuda_stream__`,
which our backend, `cuda.core` and torch all implement, so an adapter never imports a backend. Scratch memory is
taken on the default stream and synchronized before anyone uses it, inside `relaxed_capture`: that is legal while
another stream is being captured (measured on an RTX 5080 with cuSPARSE 12.8), and the pointer stays valid in the
graph. Planning is not: a plan made while a capture is open leaves the library unable to enqueue into it, so an adapter
plans before and says in `capturable` whether it did.
"""

import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import cache
from importlib import import_module
from types import ModuleType
from typing import Protocol, TypedDict, runtime_checkable

from ..frontend.memory import Tensor, Vector
from ..layout import layout_of
from ..runtime.api import Device, Stream
from ..types.numbers.floating import FloatingPoint, bf16, f8e4m3fn, f8e5m2, f16, f32, f64
from ..types.numbers.integer import u8
from .candidates import Declined

_DATA_TYPES: dict[type[FloatingPoint], str] = {
    f16: "CUDA_R_16F",
    bf16: "CUDA_R_16BF",
    f32: "CUDA_R_32F",
    f64: "CUDA_R_64F",
    f8e4m3fn: "CUDA_R_8F_E4M3",
    f8e5m2: "CUDA_R_8F_E5M2",
}


def data_type(dtype: type[FloatingPoint]) -> int:
    if (runtime := _binding("cuda.bindings.runtime")) is None:
        raise ImportError("cuda-bindings is unavailable")
    return getattr(runtime.cudaDataType, _DATA_TYPES[dtype])


@cache
def _binding(module: str) -> ModuleType | None:
    """The binding module `module`, imported on first use so that importing krn loads no CUDA package."""
    try:
        return import_module(module)
    except ImportError, OSError:
        return None


class ArrayInterface(TypedDict):
    """The keys of `__cuda_array_interface__` that the adapters read."""

    data: tuple[int, bool]
    shape: tuple[int, ...]


@runtime_checkable
class CUDAArray(Protocol):
    """Any CUDA array: the open standard of Numba, CuPy and torch, which our `CUDATensor` implements."""

    @property
    def __cuda_array_interface__(self) -> ArrayInterface: ...


def address(tensor: Tensor) -> int:
    """The device address of the first element of a dense row-major tensor.

    A vendor routine is told the extents alone, so it would read a strided or transposed view as if it were dense
    (a transposed left operand of a cuBLASLt product was wrong on the RTX 4090, 2026-11-15). Such an operand is
    declined, and the dispatcher takes the next candidate, whose kernels read the strides. A matrix operand of a
    product goes through `matrix_address`, which also takes a transposed view."""
    if not isinstance(tensor, CUDAArray):
        raise TypeError(f"{type(tensor).__name__} is not CUDA device memory")
    layout = layout_of(tensor)
    if not (layout.contiguous and layout.row_major):
        raise Declined(
            f"a vendor routine reads dense row-major memory, and an operand of shape {tensor.shape} is a strided "
            "view; make it dense with .copy(), or let krn's own kernels read its strides"
        )
    return tensor.__cuda_array_interface__["data"][0]


def matrix_address(tensor: Tensor) -> tuple[int, bool]:
    """The device address of a matrix operand and whether it is held transposed: a dense row-major matrix, or the
    transposed view of one, whose bytes are that dense matrix with its axes exchanged, which a vendor product reads by
    its transpose flag. Any other view is declined as `address` declines it."""
    if not isinstance(tensor, CUDAArray):
        raise TypeError(f"{type(tensor).__name__} is not CUDA device memory")
    layout = layout_of(tensor)
    if layout.contiguous and layout.order == (1, 0):
        return tensor.__cuda_array_interface__["data"][0], True
    return address(tensor), False


def handle(stream: Stream) -> int:
    """The CUstream of one of our CUDA streams: the runtime's class, not a protocol, so a foreign stream is refused."""
    from ..runtime.cuda_backend import CUDAStream  # local: the backend imports cuda-bindings, which a Mac lacks

    if not isinstance(stream, CUDAStream):
        raise TypeError(f"{type(stream).__name__} is not a CUDA stream of the krn backend")
    return stream.handle


def unavailable(version: Callable[[], int]) -> str | None:
    """Why a library or a CUDA device cannot be used."""
    try:
        version()
        status, count = driver().cuDeviceGetCount()
        _check(status)
        if not count:
            return "no CUDA device is available"
    except (ImportError, OSError, RuntimeError) as error:
        return str(error)
    return None


def driver():
    """The CUDA driver API, initialized: cuInit returns at once after the first call."""
    if (cu := _binding("cuda.bindings.driver")) is None:
        raise ImportError("cuda-bindings and a CUDA driver are unavailable")
    _check(cu.cuInit(0)[0])
    return cu


def _check(status: int) -> None:
    if status:
        raise RuntimeError(f"CUDA driver returned {status}")


@contextmanager
def relaxed_capture() -> Generator[None]:
    """Let the calling thread make calls that a stream capture forbids (allocation, synchronization), then restore."""
    api = driver()
    status, mode = api.cuThreadExchangeStreamCaptureMode(api.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED)
    _check(status)
    try:
        yield
    finally:
        _check(api.cuThreadExchangeStreamCaptureMode(mode)[0])


def sync(stream: Stream) -> None:
    """Block the calling thread until the work queued on `stream` has run."""
    api = driver()
    _check(api.cuStreamSynchronize(api.CUstream(handle(stream)))[0])


def allocate(device: Device, nbytes: int) -> Vector[u8]:
    """Device memory that is ready for any stream: made on the default stream, then waited for. Stream-ordered
    allocation and the wait are not allowed on the capturing thread, so both run in a relaxed window, where they
    take no part in the capture."""
    with relaxed_capture(), device.default_stream:
        scratch = device._empty(u8, max(nbytes, 1))
        sync(device.default_stream)
    return scratch


class Scratch:
    """The workspace of one stream. It grows to the next power of two that fits a request, so it is reallocated once per
    size class. A buffer it outgrew stays alive, because work already queued, or a graph recorded with its address, may
    still read it; the outgrown buffers are distinct powers of two below the current one, so together they stay under
    the current buffer's size."""

    def __init__(self, device: Device) -> None:
        self.device, self.retired = device, []
        self.buffer = allocate(device, 0)

    def at_least(self, nbytes: int) -> int:
        """The address of a buffer of at least `nbytes`."""
        if self.buffer.shape[0] < nbytes:
            self.retired.append(self.buffer)
            self.buffer = allocate(self.device, 1 << (nbytes - 1).bit_length())
        return address(self.buffer)


class PerThread[T]:
    """One resource per CUDA context and thread, made on first use."""

    def __init__(self, make: Callable[[], T]) -> None:
        self._make, self._local = make, threading.local()

    def __call__(self) -> T:
        context = 0
        if _binding("cuda.bindings.driver") is not None:
            status, current = driver().cuCtxGetCurrent()
            _check(status)
            context = int(current)
        try:
            resources = self._local.resources
        except AttributeError:
            resources = self._local.resources = {}
        try:
            return resources[context]
        except KeyError:
            resource = resources[context] = self._make()
            return resource
