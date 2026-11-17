"""Metal Performance Shaders: Apple's own matrix multiply on the GPU, for float32 and float16 buffers.

`multiply` is the work: it encodes an `MPSMatrixMultiplication` on a command buffer. The candidate hands it the Metal
buffers of the tensors, which the Metal backend of the runtime provides as `tensor.buffer` and `stream.queue`; until
that backend exists, `multiply` is driven directly. MPS has no epilogue. Apple documents no precision mode for
`MPSMatrixMultiplication`, so EXACT and STRICT encode the same call and no f16 accumulation is promised; no Metal run
has measured it.

PyObjC's Metal bindings are imported on first use, so importing this module on any machine stays cheap.
"""

import platform
from importlib.util import find_spec
from typing import TYPE_CHECKING

from krn.facts.targets import Apple, Target
from krn.runtime.api import Stream
from krn.types.numbers.floating import FloatingPoint, f16, f32, fp

from .candidates import Declined, Epilogue, MatmulCandidate, Op, Operands, Origin, Problem

if TYPE_CHECKING:
    import Metal


def multiply(
    device: Metal.MTLDevice,
    command: Metal.MTLCommandBuffer,
    buffers: tuple[Metal.MTLBuffer, ...],
    shape: tuple[int, ...],
    dtype: type[FloatingPoint],
) -> None:
    """Encode `out = a @ b` for row-major matrices of `dtype`; `shape` is (m, n, k) and `buffers` are a, b and out."""
    import MetalPerformanceShaders as mps

    types: dict[type[FloatingPoint], tuple[int, int]] = {
        f32: (mps.MPSDataTypeFloat32, 4),
        f16: (mps.MPSDataTypeFloat16, 2),
    }
    (m, n, k), (code, size) = shape, types[dtype]

    def matrix(buffer: Metal.MTLBuffer, rows: int, columns: int) -> mps.MPSMatrix:
        descriptor = mps.MPSMatrixDescriptor.matrixDescriptorWithRows_columns_rowBytes_dataType_(
            rows, columns, columns * size, code
        )
        return mps.MPSMatrix.alloc().initWithBuffer_descriptor_(buffer, descriptor)

    product = mps.MPSMatrixMultiplication.alloc()
    kernel = product.initWithDevice_transposeLeft_transposeRight_resultRows_resultColumns_interiorColumns_alpha_beta_(
        device, False, False, m, n, k, 1.0, 0.0
    )
    a, b, out = buffers
    kernel.encodeToCommandBuffer_leftMatrix_rightMatrix_resultMatrix_(
        command, matrix(a, m, k), matrix(b, k, n), matrix(out, m, n)
    )


class Mps(MatmulCandidate):
    name, op, origin, version = "mps", Op.MATMUL, Origin.VENDOR, platform.mac_ver()[0]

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
        raise Declined(
            "MPS needs the Metal buffers of the tensors and the stream's queue, which the Metal backend of the runtime "
            "does not provide yet; call the multiply function directly until it does"
        )


CANDIDATES = [Mps()]
