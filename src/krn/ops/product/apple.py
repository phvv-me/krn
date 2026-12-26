from collections.abc import Callable

from ...compiler.contract import Reproducibility
from ...frontend.memory import Matrix, Tensor
from ...lang.apple import mps, mpsgraph, npu
from ...runtime.api import Stream
from ...types.numbers.floating import bf16
from ..candidates import Compute, Declined, Epilogue, Operands, Problem


def _discarding(prepared: Callable[[], Matrix] | Callable[[], Tensor]) -> Callable[[], None]:
    """What a prepared product of a vendor module runs: it returns a result, and a body returns nothing."""

    def run() -> None:
        prepared()

    return run


def _native(problem: Problem, who: str) -> None:
    """Refuse, naming `who`, what a vendor body does not take of a product.

    That is an epilogue, a reduced precision, a numerical guarantee or arithmetic its library does not report. The
    portable body refuses or runs those."""
    contract = problem.contract
    if problem.epilogue is not Epilogue.NONE:
        raise Declined(f"{who} has no {problem.epilogue} epilogue")
    if problem.precision not in (Compute.EXACT, Compute.STRICT):
        raise Declined(f"{who} has no {problem.precision} precision contract")
    if contract.reproducibility is not Reproducibility.NATIVE or contract.invariance or problem.arithmetic is not None:
        raise Declined(f"{who} guarantees the arithmetic of the device, and the call asks for more")


def metal_graph(operands: Operands, problem: Problem, stream: Stream | None) -> None:
    """Use MPSGraph for bfloat16 products."""
    prepared_graph(operands, problem, stream)()


def metal_performance_shaders(operands: Operands, problem: Problem, stream: Stream | None) -> None:
    """MPS's matrix multiplication, for float16 and float32."""
    prepared_mps(operands, problem, stream)()


def prepared_graph(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    """The MPSGraph product of `operands`, compiled once."""
    _native(problem, "MPSGraph")
    if problem.dtypes != (bf16, bf16, bf16):
        raise Declined("MPSGraph takes the product of bfloat16 matrices; MPS takes float16 and float32 ones")
    return _discarding(mpsgraph.prepare(operands.a, operands.b, operands.out, stream=stream))


def prepared_mps(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    """The MPS product of `operands`, its kernel and matrix descriptors made once."""
    _native(problem, "MPS")
    return _discarding(mps.prepare(operands.a, operands.b, operands.out, stream=stream))


def prepared_neural_engine(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    """The Neural Engine product of `operands`, its program and surfaces made once."""
    _native(problem, "the NPU")
    return _discarding(npu.prepare(operands.a, operands.b, operands.out, stream=stream))
