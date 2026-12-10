import ctypes
import weakref
from functools import cache
from importlib import import_module
from math import prod
from types import ModuleType

from ..._internals.cuda import libraries
from ...frontend.memory import Tensor
from ...lib.candidates import Declined
from ...runtime.api import Stream
from ...types.numbers.floating import f64


@cache
def library() -> ModuleType | None:
    """nvmath's cuBLAS bindings, None where the wheel is absent."""
    try:
        return import_module("nvmath.bindings.cublas")
    except ImportError, OSError:
        return None


class Session:
    """The cuBLAS handle of one thread and context."""

    def __init__(self) -> None:
        api = library()
        assert api is not None
        self.handle: int = api.create()
        self._finalizer = weakref.finalize(self, api.destroy, self.handle)


_sessions = libraries.PerThread(Session)


def _dense(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    """The byte strides of dense row-major memory of `shape`."""
    return tuple(itemsize * prod(shape[axis + 1 :]) for axis in range(len(shape)))


def _stack(tensor: Tensor) -> tuple[int, bool]:
    """The address of a stack's first matrix, and whether each matrix is held transposed: the stack is dense row-major
    memory, or the view of such memory with its last two axes exchanged, which the product reads by its flag."""
    if not isinstance(tensor, libraries.CUDAArray):
        raise TypeError(f"{type(tensor).__name__} is not CUDA device memory")
    view = tensor.view
    *lead, rows, columns = view.shape
    for transposed in (False, True):
        *outer, last, inner = _dense((*lead, columns, rows) if transposed else view.shape, view.itemsize)
        if view.byte_strides == ((*outer, inner, last) if transposed else (*outer, last, inner)):
            return tensor.__cuda_array_interface__["data"][0], transposed
    raise Declined(
        f"a vendor product of stacks reads dense row-major matrices or their transposes, and an operand of shape "
        f"{tensor.shape} is a strided view; make it dense with .copy()"
    )


def multiply(a: Tensor, b: Tensor, out: Tensor, stream: Stream) -> None:
    """Queue `out[p] = a[p] @ b[p]` for every matrix `p` of the stacks on `stream`, as one strided batch call, keeping
    the operands until it completes. cuBLAS reads column-major memory, so it is given the transposed product
    `out[p].T = b[p].T @ a[p].T`, whose operands are the same bytes."""
    api = library()
    if api is None or a.shape[-1] == 0:
        raise Declined("cuBLAS strided batch needs its bindings and a nonempty contraction")
    double = a.dtype is f64
    scalar = ctypes.c_double if double else ctypes.c_float
    *lead, m, k = a.shape
    n = b.shape[-1]
    (left, left_held), (right, right_held), (result, result_held) = _stack(a), _stack(b), _stack(out)
    if result_held:
        raise Declined(f"a vendor product of stacks writes dense row-major matrices, and `out` of {out.shape} is not")
    session = _sessions()
    api.set_stream(session.handle, libraries.handle(stream))
    one, zero = scalar(1), scalar(0)
    input_type = libraries.data_type(a.dtype)
    try:
        api.gemm_strided_batched_ex(
            session.handle,
            api.Operation.T if right_held else api.Operation.N,
            api.Operation.T if left_held else api.Operation.N,
            n,
            m,
            k,
            ctypes.addressof(one),
            right,
            input_type,
            k if right_held else n,
            k * n,
            left,
            input_type,
            m if left_held else k,
            m * k,
            ctypes.addressof(zero),
            result,
            libraries.data_type(out.dtype),
            n,
            m * n,
            prod(lead),
            api.ComputeType.COMPUTE_64F if double else api.ComputeType.COMPUTE_32F,
            api.GemmAlgo.DFALT,
        )
    except api.cuBLASError as error:
        if error.status in (api.Status.NOT_SUPPORTED, api.Status.ARCH_MISMATCH):
            raise Declined(f"cuBLAS cannot run this batched product on {a.device.target.arch}: {error}") from error
        raise
    stream.keep(a, b, out)
