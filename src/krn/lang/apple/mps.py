import platform
from importlib.util import find_spec
from typing import TYPE_CHECKING

from ..._internals.metal_guards import metal_stream, metal_tensor
from ...facts.targets import Apple, Target
from ...frontend.memory import Matrix
from ...lib.candidates import Declined, Epilogue, LayoutDeclined, MatmulCandidate, Op, Operands, Origin, Problem
from ...runtime.api import Stream
from ...types.numbers.floating import FloatingPoint, f16, f32, fp

if TYPE_CHECKING:
    import Metal


type Held = tuple[Metal.MTLBuffer, int, int, bool]


def multiply(
    device: Metal.MTLDevice,
    command: Metal.MTLCommandBuffer,
    held: tuple[Held, ...],
    shape: tuple[int, ...],
    dtype: type[FloatingPoint],
) -> None:
    """Encode `out = a @ b` for matrices of `dtype`; `shape` is (m, n, k) and `held` are a, b and out, each as `_held`
    gives it: its buffer, the byte offset of its first element, the bytes from one stored row to the next, and whether
    it is stored transposed, which MPS reads by a flag of the product."""
    import MetalPerformanceShaders as mps

    codes: dict[type[FloatingPoint], int] = {f32: mps.MPSDataTypeFloat32, f16: mps.MPSDataTypeFloat16}
    (m, n, k), code = shape, codes[dtype]

    def matrix(place: Held, rows: int, columns: int) -> mps.MPSMatrix:
        buffer, offset, row_bytes, transposed = place
        stored = (columns, rows) if transposed else (rows, columns)
        descriptor = mps.MPSMatrixDescriptor.matrixDescriptorWithRows_columns_rowBytes_dataType_(
            *stored, row_bytes, code
        )
        return mps.MPSMatrix.alloc().initWithBuffer_offset_descriptor_(buffer, offset, descriptor)

    a, b, out = held
    product = mps.MPSMatrixMultiplication.alloc()
    kernel = product.initWithDevice_transposeLeft_transposeRight_resultRows_resultColumns_interiorColumns_alpha_beta_(
        device, a[3], b[3], m, n, k, 1.0, 0.0
    )
    kernel.encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix_(
        command, matrix(a, m, k), matrix(b, k, n), matrix(out, m, n)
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
        if not {*problem.dtypes} <= {f16, f32} or len(set(problem.dtypes)) != 1:
            return f"MPS takes f16 or f32 in all three matrices, not {', '.join(d.__name__ for d in problem.dtypes)}"
        if problem.epilogue is not Epilogue.NONE:
            return f"MPS has no {problem.epilogue} epilogue"
        return None

    def run[S: fp](self, problem: Problem, operands: Operands[S], stream: Stream) -> None:
        if (queue := metal_stream(stream)) is None:
            raise Declined(f"MPS encodes on a Metal command queue, and a {type(stream).__name__} has none")
        held = _held(operands.a), _held(operands.b), _held(operands.out)
        if held[2][3]:
            raise LayoutDeclined("MPS writes rows of adjacent elements, and `out` is a transposed view")
        m, k = operands.a.shape
        shape, dtype = (m, operands.b.shape[1], k), problem.dtypes[0]
        queue.encode(lambda command: multiply(held[2][0].device(), command, held, shape, dtype))
        stream.produced((operands.out,))
        stream.keep(operands.a, operands.b, operands.out)


CANDIDATES = [Mps()]
