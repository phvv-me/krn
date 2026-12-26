from collections.abc import Callable

from ...._internals.il.llvm import sparse_mma
from ....compiler.dtypes import from_sketch
from ....facts.targets import Target
from ....la.sparse import NM
from ....lang.nv import _nm_launch, loaded, nm_matmul, sparse_unit_refusal
from ....runtime.api import Stream
from ....types.numbers.floating import bf16, f16, f32, name_of
from ...candidates import Op, Origin, Problem, SpmmCandidate, SpmmOperands
from .version import digest

SOURCES = ("lang/nv/__init__.py", "la/sparse/structured.py", "_internals/il/llvm/sparse_mma.py")


class OursSpmmNm(SpmmCandidate):
    """Multiply 2:4 operands on NVIDIA sparse tensor cores and optionally round at the store."""

    name, op, origin = "ours:nm24", Op.SPMM, Origin.OURS

    def _selection(self, problem: Problem, target: Target) -> sparse_mma.Selection:
        rows, k, _, n = problem.shape
        ins = sparse_mma.instruction(
            from_sketch(problem.dtypes[0]), 2, 4, target.arch, narrow=problem.dtypes[2] is not f32
        )
        return sparse_mma.select(ins, rows, n, k, arch=target.arch)

    def implementation(self, problem: Problem, target: Target) -> str:
        return self._selection(problem, target).name

    def parameters(self, problem: Problem, target: Target) -> tuple[tuple[str, str | int], ...]:
        selected = self._selection(problem, target)
        tile = selected.tile
        return (
            ("policy", selected.reason),
            ("instruction", "mma.sp"),
            ("accumulator", "f32"),
            ("output", name_of(problem.dtypes[2])),
            ("block_m", tile.block_m),
            ("block_n", tile.block_n),
            ("blocks", selected.blocks),
            ("threads", tile.threads),
            ("warps_m", tile.warps_m),
            ("warps_n", tile.warps_n),
            ("stage_steps", tile.stage_steps),
            ("stages", tile.stages),
            ("unroll", tile.unroll),
            ("layout", "xor" if tile.swizzle else "padded"),
            ("stores", "coalesced" if tile.coalesced else "pairs"),
            ("fixed_k", tile.fixed_k),
            ("fixed_n", tile.fixed_n),
            ("shared_bytes", selected.shared),
        )

    def capturable(self, problem: Problem, operands: SpmmOperands | None) -> bool:
        return operands is None or (
            isinstance(operands.matrix, NM)
            and loaded(operands.matrix, problem.shape[3], narrow=problem.dtypes[2] is not f32)
        )

    def library_version(self) -> str:
        return digest(*SOURCES)

    def refusal(self, problem: Problem, target: Target) -> str | None:
        if problem.layout != "NM":
            return f"ours:nm24 takes a 2:4 NM matrix, not {problem.layout}"
        if reason := sparse_unit_refusal(target):
            return reason
        if problem.dtypes[0] not in (f16, bf16) or len(set(problem.dtypes[:2])) != 1:
            names = ", ".join(name_of(d) for d in problem.dtypes[:2])
            return f"the 2:4 product takes f16 or bf16 operands of one dtype, got {names}"
        if problem.dtypes[2] not in (f32, problem.dtypes[0]):
            return f"the 2:4 product writes f32 or the input dtype, got {name_of(problem.dtypes[2])}"
        if problem.shape[3] % 8:
            return f"the 2:4 product tiles the columns of b by 8, so {problem.shape[3]} columns do not fit"
        return None

    def prepare(self, problem: Problem, operands: SpmmOperands, stream: Stream) -> Callable[[], None]:
        if not isinstance(operands.matrix, NM):
            raise TypeError("structured launch requires NM")
        with stream:
            _, run = _nm_launch(operands.matrix, operands.x, operands.out, "exact", prepare=True)
        assert run is not None
        return run

    def run(self, problem: Problem, operands: SpmmOperands, stream: Stream) -> None:
        if not isinstance(operands.matrix, NM):
            raise TypeError("the 2:4 product was refused every matrix that is not NM")
        with stream:
            nm_matmul(operands.matrix, operands.x, out=operands.out)
