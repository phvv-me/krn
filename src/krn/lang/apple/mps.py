import platform
import threading
from functools import lru_cache
from importlib.util import find_spec
from typing import TYPE_CHECKING

from ..._internals.metal_guards import metal_stream, metal_tensor
from ...facts.targets import Apple, Target
from ...frontend.memory import Matrix
from ...lib.candidates import Declined, Epilogue, LayoutDeclined, MatmulCandidate, Op, Operands, Origin, Problem
from ...runtime.api import Stream
from ...types.numbers.floating import FloatingPoint, bf16, f16, f32, fp
from . import mpsgraph

if TYPE_CHECKING:
    import Metal
    import MetalPerformanceShaders as mps


type Held = tuple[Metal.MTLBuffer, int, int, bool]

# the types of a, b and the result that MPS multiplies: one float type, or float16 operands into a float32 result
TAKEN = ((f16, f16, f16), (f32, f32, f32), (f16, f16, f32))


def multiply(
    device: Metal.MTLDevice,
    command: Metal.MTLCommandBuffer,
    held: tuple[Held, ...],
    shape: tuple[int, ...],
    dtypes: tuple[type[FloatingPoint], ...],
) -> None:
    """Encode `out = a @ b`; `shape` is (m, n, k), `dtypes` those of a, b and out, and `held` are the three matrices,
    each as `_held` gives it: its buffer, the byte offset of its first element, the bytes from one stored row to the
    next, and whether it is stored transposed, which MPS reads by a flag of the product."""
    import MetalPerformanceShaders as mps

    codes: dict[type[FloatingPoint], int] = {f32: mps.MPSDataTypeFloat32, f16: mps.MPSDataTypeFloat16}
    (m, n, k) = shape

    def matrix(place: Held, rows: int, columns: int, dtype: type[FloatingPoint]) -> mps.MPSMatrix:
        buffer, offset, row_bytes, transposed = place
        stored = (columns, rows) if transposed else (rows, columns)
        descriptor = mps.MPSMatrixDescriptor.matrixDescriptorWithRows_columns_rowBytes_dataType_(
            *stored, row_bytes, codes[dtype]
        )
        return mps.MPSMatrix.alloc().initWithBuffer_offset_descriptor_(buffer, offset, descriptor)

    a, b, out = held
    _product(
        device, a[3], b[3], (m, n, k), threading.get_ident()
    ).encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix_(
        command, matrix(a, m, k, dtypes[0]), matrix(b, k, n, dtypes[1]), matrix(out, m, n, dtypes[2])
    )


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


class Mps(MatmulCandidate):
    # the adapter's revision joins the system's version: before r1 it declined every problem, so a winner stored then
    # was measured without it and is measured again
    name, op, origin, version = "mps", Op.MATMUL, Origin.VENDOR, f"{platform.mac_ver()[0]}-r1"

    def unavailable(self, target: Target) -> str | None:
        """Why MPS cannot run on this machine: its Metal bindings are missing, so the import would fail on first use."""
        if find_spec("Metal") is None or find_spec("MetalPerformanceShaders") is None:
            return "the Metal and MetalPerformanceShaders bindings (PyObjC) are not installed on this machine"
        return None

    def refusal(self, problem: Problem, target: Target) -> str | None:
        if not isinstance(target, Apple):
            return f"MPS multiplies Metal buffers, and {target.arch} tensors are not"
        if problem.dtypes not in TAKEN:
            names = ", ".join(d.__name__ for d in problem.dtypes)
            return f"MPS takes f16 or f32 in all three matrices, or f16 operands into f32, not {names}"
        if problem.epilogue is not Epilogue.NONE:
            return f"MPS has no {problem.epilogue} epilogue"
        return None

    def run[S: fp](self, problem: Problem, operands: Operands[S], stream: Stream) -> None:
        self.run_rows(problem, operands, stream, 0)

    def run_rows[S: fp](self, problem: Problem, operands: Operands[S], stream: Stream, first: int) -> None:
        """Enqueue `out[first:] = a[first:] @ b`, the rows from `first` on, which the NPU leaves to the GPU when it
        takes the rows before (`krn.lang.apple.npu`)."""
        if (queue := metal_stream(stream)) is None:
            raise Declined(f"MPS encodes on a Metal command queue, and a {type(stream).__name__} has none")
        (a, a_offset, a_row, a_transposed), b, (out, out_offset, out_row, out_transposed) = (
            _held(operands.a),
            _held(operands.b),
            _held(operands.out),
        )
        if out_transposed or (first and a_transposed):
            raise LayoutDeclined("MPS writes rows of adjacent elements, and `out` is a transposed view")
        held = (
            (a, a_offset + first * a_row, a_row, a_transposed),
            b,
            (out, out_offset + first * out_row, out_row, out_transposed),
        )
        m, k = operands.a.shape
        shape = (m - first, operands.b.shape[1], k)
        queue.encode(lambda command: multiply(out.device(), command, held, shape, problem.dtypes))
        stream.produced((operands.out,))
        stream.keep(operands.a, operands.b, operands.out)


class MpsGraph(MatmulCandidate):
    """A compiled MPSGraph product, the route of bfloat16 matrices, which MPSMatrixMultiplication has no type for. A
    float16 or float32 product takes `Mps`: the graph is no faster for them, and for float16 it is twice as slow
    (roadmap/05-profiling/product-schedules.md#apple-matmul-table)."""

    name, op, origin, version = "mpsgraph", Op.MATMUL, Origin.VENDOR, f"{platform.mac_ver()[0]}-r1"

    def unavailable(self, target: Target) -> str | None:
        """Why MPSGraph cannot run on this machine: its PyObjC binding is missing."""
        if find_spec("Metal") is None or find_spec("MetalPerformanceShadersGraph") is None:
            return "the Metal and MetalPerformanceShadersGraph bindings (PyObjC) are not installed on this machine"
        return None

    def refusal(self, problem: Problem, target: Target) -> str | None:
        if not isinstance(target, Apple):
            return f"MPSGraph multiplies Metal buffers, and {target.arch} tensors are not"
        if set(problem.dtypes) != {bf16}:
            return "MPSGraph takes the product of bfloat16 matrices; MPS takes float16 and float32 ones"
        if problem.epilogue is not Epilogue.NONE:
            return f"MPSGraph has no {problem.epilogue} epilogue"
        return None

    def run[S: fp](self, problem: Problem, operands: Operands[S], stream: Stream) -> None:
        a, b, out = operands.a, operands.b, operands.out
        if not mpsgraph.takes(a, b, out, types=mpsgraph.PRODUCT_TYPES):
            raise LayoutDeclined("MPSGraph reads dense matrices from the start of their buffers")
        mpsgraph.multiply(a, b, out, stream)


CANDIDATES = [Mps(), MpsGraph()]
