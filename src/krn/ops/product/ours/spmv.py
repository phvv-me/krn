from ....compiler.contract import Reproducibility
from ....facts.targets import Dtype, Feature, Target
from ....frontend.geometry import Items
from ....la.sparse import Coo, clear, spmv, spmv_coo, spmv_vector
from ....runtime.api import Stream
from ....types.numbers.floating import bf16, f16, f32, f64, name_of, widens_to
from ...candidates import Op, Origin, Problem, SpmvCandidate, SpmvOperands
from . import version


def sparse_refusal(problem: Problem, target: Target) -> str | None:
    names = ", ".join(name_of(d) for d in problem.dtypes)
    if bf16 in problem.dtypes and Dtype.BF16 not in target.storage:
        return f"{target.arch} lacks bf16 storage for {names}"
    if not set(problem.dtypes) <= {f16, bf16, f32, f64}:
        return f"our sparse kernels take f16, bf16, f32 and f64, got {names}"
    if f64 in problem.dtypes and not target.has(Feature.FLOAT64):
        return f"our sparse kernels need FLOAT64 for {names}; {target.arch} lacks it"
    if not all(widens_to(dtype, problem.dtypes[2]) for dtype in problem.dtypes[:2]):
        return f"our sparse kernels need both inputs to convert losslessly to the output dtype, got {names}"
    return None


class OursSpmv(SpmvCandidate):
    """A thread to a row, or a warp to a row when the average row is at least a warp long, and one atomic add per
    entry for `Coo`. On the ten matrices of `experiments/sparse_bench.py` the rule picked the faster of the two
    kernels every time."""

    name, op, origin = "ours", Op.SPMV, Origin.OURS
    guarantees = frozenset({Reproducibility.NATIVE, Reproducibility.REPEATABLE})

    def _thread(self, problem: Problem, operands: SpmvOperands, stream: Stream) -> None:
        matrix, x, out = operands.matrix, operands.x, operands.out
        with stream:
            if isinstance(matrix, Coo):
                clear(out)
                spmv_coo(matrix, x, out)
            else:
                spmv(matrix, x, out)

    def _warp(self, problem: Problem, operands: SpmvOperands, stream: Stream) -> None:
        if isinstance(operands.matrix, Coo):
            self._thread(problem, operands, stream)
            return
        with stream:
            spmv_vector(
                operands.matrix,
                operands.x,
                operands.out,
                launch=Items(problem.shape[0] * stream.device.target.warp_size),
            )

    def library_version(self) -> str:
        return version.own()

    def refusal(self, problem: Problem, target: Target) -> str | None:
        if reason := sparse_refusal(problem, target):
            return reason
        if problem.layout == "Coo" and problem.contract.reproducibility is Reproducibility.REPEATABLE:
            return "our COO float atomics add in any order and are not bitwise deterministic under REPEATABLE"
        if problem.layout == "Coo" and problem.dtypes[2] == f16:
            return "our COO kernel needs atomic.add, which has no f16 output support yet"
        return None

    def implementation(self, problem: Problem, target: Target) -> str:
        if problem.layout == "Coo":
            return "spmv_coo"
        rows, _, entries = problem.shape
        if target.has(Feature.WARP_SHUFFLE) and entries >= rows * target.warp_size:
            return "spmv_vector"
        return "spmv"

    def run(self, problem: Problem, operands: SpmvOperands, stream: Stream) -> None:
        if self.implementation(problem, stream.device.target) == "spmv_vector":
            self._warp(problem, operands, stream)
        else:
            self._thread(problem, operands, stream)
