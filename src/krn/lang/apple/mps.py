"""Metal Performance Shaders' matrix multiplication, the GPU's own product kernel, as a plain function of krn tensors.

`matmul(a, b, out)` multiplies float16 matrices, float32 matrices, or float16 matrices into a float32 result, in place
in the tensors' Metal buffers and queued on the current stream, with no copy. A transposed view is read by a flag of the
product, a row-strided one by its row pitch. `matmul` raises `Declined` for what MPS does not take (another type, a
tensor that is not a Metal buffer of rows of adjacent elements), naming the reason, and `takes` answers the same
question without calling. The host `@` (`krn.lib.matmul`) reaches it as the body `mps` of one `General`, and the Neural
Engine's split gives it the rows the engine leaves (`first`).
"""

import platform
import threading
from collections.abc import Callable
from functools import lru_cache
from importlib.util import find_spec
from typing import TYPE_CHECKING

from ..._internals.metal_guards import metal_stream, metal_tensor, product_stream
from ...facts.targets import Apple
from ...frontend.memory import Matrix
from ...lib.candidates import Declined, LayoutDeclined
from ...runtime.api import Stream
from ...runtime.launcher import record_launch_device
from ...types.numbers.floating import FloatingPoint, f16, f32

if TYPE_CHECKING:
    import Metal
    import MetalPerformanceShaders as mps


type Held = tuple[Metal.MTLBuffer, int, int, bool]

# the types of a, b and the result that MPS multiplies: one float type, or float16 operands into a float32 result
TAKEN = ((f16, f16, f16), (f32, f32, f32), (f16, f16, f32))
VERSION = f"{platform.mac_ver()[0]}-r1"


def unavailable() -> str | None:
    """Why MPS cannot run on this machine: its Metal bindings are missing, so the import would fail on first use."""
    if find_spec("Metal") is None or find_spec("MetalPerformanceShaders") is None:
        return "the Metal and MetalPerformanceShaders bindings (PyObjC) are not installed on this machine"
    return None


def _matrix(place: Held, rows: int, columns: int, dtype: type[FloatingPoint]) -> mps.MPSMatrix:
    """The MPSMatrix over the buffer of a matrix held as `_held` gives it; a transposed one is stored the other way."""
    import MetalPerformanceShaders as mps

    codes: dict[type[FloatingPoint], int] = {f32: mps.MPSDataTypeFloat32, f16: mps.MPSDataTypeFloat16}
    buffer, offset, row_bytes, transposed = place
    stored = (columns, rows) if transposed else (rows, columns)
    descriptor = mps.MPSMatrixDescriptor.matrixDescriptorWithRows_columns_rowBytes_dataType_(
        *stored, row_bytes, codes[dtype]
    )
    return mps.MPSMatrix.alloc().initWithBuffer_offset_descriptor_(buffer, offset, descriptor)


@lru_cache(maxsize=256)
def _product(
    device: Metal.MTLDevice, transpose_left: bool, transpose_right: bool, shape: tuple[int, int, int], thread: int
) -> mps.MPSMatrixMultiplication:
    """The kernel of a product of `shape` (m, n, k), made once for each thread, since MPS kernels are not made to
    encode on two at once: it holds no buffer, and building it costs more than encoding it (50 of the 88 us a call of
    `lib.matmul` took at 256 cubed, 2026-11-30)."""
    import MetalPerformanceShaders as mps

    m, n, k = shape
    product = mps.MPSMatrixMultiplication.alloc()
    return product.initWithDevice_transposeLeft_transposeRight_resultRows_resultColumns_interiorColumns_alpha_beta_(
        device, transpose_left, transpose_right, m, n, k, 1.0, 0.0
    )


def _held(matrix: Matrix) -> Held:
    """How MPS reads `matrix`: its buffer, the byte offset of its first element, the bytes between stored rows, and
    whether the view is the transpose of what is stored. The elements of a stored row are adjacent, the rows any
    distance apart."""
    view = matrix.view
    across, along = view.byte_strides
    if (held := metal_tensor(matrix)) is not None and view.itemsize in (along, across):
        return held.buffer, view.byte_offset, across if along == view.itemsize else along, along != view.itemsize
    raise LayoutDeclined(f"MPS reads rows of adjacent elements in a Metal buffer, and a view of {view} is not")


def refusal(a: Matrix, b: Matrix, out: Matrix) -> str | None:
    """Why MPS cannot multiply `a` by `b` into `out`, or None where it can."""
    if not isinstance(a.device.target, Apple):
        return f"MPS multiplies Metal buffers, and {a.device.target.arch} tensors are not"
    dtypes = (a.dtype, b.dtype, out.dtype)
    if dtypes not in TAKEN:
        names = ", ".join(d.__name__ for d in dtypes)
        return f"MPS takes f16 or f32 in all three matrices, or f16 operands into f32, not {names}"
    return None


def takes(a: Matrix, b: Matrix, out: Matrix) -> bool:
    """Whether `matmul` multiplies these matrices, by type: a layout it cannot read is refused at the call."""
    return refusal(a, b, out) is None


def matmul(a: Matrix, b: Matrix, out: Matrix | None = None, *, first: int = 0, stream: Stream | None = None) -> Matrix:
    """`out[first:] = a[first:] @ b` with MPS, queued on `stream` (the current one) and not waited for, and `out`: the
    result is made in the type of `a` when none is given. `first` is the row to start at, for a product another device
    shares. A transposed `out` is refused, as every type and layout MPS does not read."""
    return _plan(a, b, out, first, stream)()


def prepare(
    a: Matrix, b: Matrix, out: Matrix | None = None, *, first: int = 0, stream: Stream | None = None
) -> Callable[[], Matrix]:
    """What `matmul` does for these matrices, with everything that depends on them made once: the kernel, the
    descriptors, the stream's queue. The call it returns takes no argument, queues the product and returns `out`."""
    return _plan(a, b, out, first, stream)


def _plan(a: Matrix, b: Matrix, out: Matrix | None, first: int, stream: Stream | None) -> Callable[[], Matrix]:
    """The queueing of the product of `a` by `b` rows `first` on, as a call that holds what it built: the kernel and the
    three matrices over the buffers."""
    stream = product_stream(a, b, out, stream)
    if not 0 <= first <= a.shape[0]:
        raise ValueError(f"first product row must be between 0 and {a.shape[0]}, got {first}")
    if (queue := metal_stream(stream)) is None:
        raise Declined(f"MPS encodes on a Metal command queue, and a {type(stream).__name__} has none")
    if out is None:
        out = a.device._empty(a.dtype, a.shape[0], b.shape[1])
    if reason := refusal(a, b, out):
        raise Declined(reason)
    if first == a.shape[0]:
        return lambda: out
    (a_buffer, a_offset, a_row, a_transposed), b_held, (out_buffer, out_offset, out_row, out_transposed) = (
        _held(a),
        _held(b),
        _held(out),
    )
    if out_transposed or (first and a_transposed):
        raise LayoutDeclined("MPS writes rows of adjacent elements, and `out` is a transposed view")
    m, k = a.shape
    n = b.shape[1]
    kernel = _product(out_buffer.device(), a_transposed, b_held[3], (m - first, n, k), threading.get_ident())
    matrices = (
        _matrix((a_buffer, a_offset + first * a_row, a_row, a_transposed), m - first, k, a.dtype),
        _matrix(b_held, k, n, b.dtype),
        _matrix((out_buffer, out_offset + first * out_row, out_row, out_transposed), m - first, n, out.dtype),
    )
    result = out

    def run() -> Matrix:
        queue.encode_open(
            lambda command: kernel.encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix_(command, *matrices)
        )
        record_launch_device(stream.device)
        stream.produced((result,))
        stream.keep(a, b, result)
        return result

    return run
