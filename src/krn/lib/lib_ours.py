from collections.abc import Callable
from dataclasses import replace
from functools import cache
from hashlib import sha256
from pathlib import Path
from weakref import WeakKeyDictionary

from ..compiler.contract import Reproducibility
from ..facts.targets import Apple, Feature, Target
from ..frontend.geometry import Items, Tiles
from ..frontend.tensor import Tensor
from ..la.sparse import NM, Coo, clear, spmm, spmv, spmv_coo, spmv_vector
from ..lang.nv import loaded, nm_matmul, sparse_unit_refusal
from ..runtime.api import Device, Stream, current_stream, default_device
from ..types.numbers.floating import FloatingPoint, bf16, f16, f32, f64, name_of, widens_to
from .candidates import (
    Epilogue,
    MatmulCandidate,
    Op,
    Operands,
    Origin,
    Problem,
    SpmmCandidate,
    SpmmOperands,
    SpmvCandidate,
    SpmvOperands,
)
from .lib_kernels import MatmulTiling, matmul_epilogue

FLAGS = {
    Epilogue.NONE: {},
    Epilogue.BIAS: {"bias": True},
    Epilogue.RELU: {"relu": True},
    Epilogue.GELU: {"gelu": True},
    Epilogue.BIAS_RELU: {"bias": True, "relu": True},
    Epilogue.BIAS_GELU: {"bias": True, "gelu": True},
    Epilogue.SILU: {"silu": True},
}


@cache
def _digest(*names: str) -> str:
    root = Path(__file__).parent
    return sha256(b"".join((root / name).read_bytes() for name in names)).hexdigest()[:16]


@cache
def _kernel_version() -> str:
    return _digest("lib_kernels.py", "../la/sparse.py")


@cache
def _nm_version() -> str:
    return _digest("../lang/nv/__init__.py", "../la/sparse.py", "../_internals/nvvm/sparse_mma.py")


_EMPTY_BIAS: WeakKeyDictionary[Device, dict[type[FloatingPoint], Tensor]] = WeakKeyDictionary()


def _no_bias(device: Device, dtype: type[FloatingPoint]) -> Tensor:
    """The tensor a product with no bias passes the epilogue kernel, which never reads it: made once for each device
    and type, since making it took 27 of the 49 us a call of this product cost over a launch at 256 cubed (2026-11-30).
    It has 4,096 elements, since a launch that passes a tensor of one element costs 15 us more on the M4 Pro than one
    that passes one of 4,096 (2026-11-30; the cause is not found)."""
    held = _EMPTY_BIAS.setdefault(device, {})
    if dtype not in held:
        held[dtype] = device._empty(dtype, 4096)
    return held[dtype]


class _KernelVersion:
    def library_version(self) -> str:
        return _kernel_version()


class Ours(_KernelVersion, MatmulCandidate):
    name, op, origin = "ours", Op.MATMUL, Origin.OURS
    guarantees = frozenset({Reproducibility.NATIVE, Reproducibility.REPEATABLE})

    def refusal(self, problem: Problem, target: Target) -> str | None:
        taken = (f16, *((bf16,) if isinstance(target, Apple) else ()), f32, f64)
        if len(set(problem.dtypes)) != 1 or problem.dtypes[0] not in taken:
            names = [name_of(d) for d in taken]
            return (
                "our matmul_epilogue kernel takes one F for a, b, bias and out: "
                f"all dtypes must be the same {', '.join(names[:-1])} or {names[-1]}; "
                f"got {', '.join(name_of(d) for d in problem.dtypes)}"
            )
        if problem.dtypes[0] == f64 and Feature.FLOAT64 not in target.features:
            return (
                f"our float64 matmul needs float64 arithmetic, which {target.arch} lacks; "
                "use float32 operands, or a target with float64 (the CPU or an NVIDIA device)"
            )
        return None

    def run(self, problem: Problem, operands: Operands, stream: Stream) -> None:
        self.prepare(problem, operands, stream)()

    def prepare(self, problem: Problem, operands: Operands, stream: Stream) -> Callable[[], None]:
        """The launch of this product with what it holds made once: the empty bias a product with none takes, the
        tiling, and the launch geometry. The call it returns takes no argument and enqueues the kernel."""
        a, b, out, device = operands.a, operands.b, operands.out, stream.device
        bias = operands.bias or _no_bias(stream.device, a.dtype)
        flags = FLAGS[problem.epilogue]
        if (schedule := schedule_of(stream.device.target, problem)) is None:
            tiling, launch = MatmulTiling(**flags), None
        else:
            rows, cols, step, threads = schedule
            tiling = MatmulTiling(bm=rows, bn=cols, bk=step, **flags)
            launch = replace(Tiles(out.shape, (rows, cols)).blocks, threads=threads)

        def enqueue() -> None:
            if launch is None:
                matmul_epilogue[tiling](a, b, bias, out)
            else:
                matmul_epilogue[tiling](a, b, bias, out, launch=launch)

        def run() -> None:
            if (current_stream.get() or device.default_stream) is stream:
                return enqueue()
            with stream:
                enqueue()

        return run


# The schedules of the product on an Apple GPU, as (rows, columns, K step, threads) of one block: the sweeps of
# 2026-11-30 (roadmap/05-profiling/product-schedules.md#apple-schedules) put the fastest block within 2% of 64 by 64
# with a K step of 16 and 128 threads at every size from 512 cubed up and at every type, and 1.5 to 2 times faster
# with 32 by 32 below it. Another target takes the kernel's own 16 by 16 by 8 tile.
APPLE_SMALL = (32, 32, 32, 128)
APPLE_LARGE = (64, 64, 16, 128)
APPLE_SMALL_ELEMENTS = 256 * 256


def schedule_of(target: Target, problem: Problem) -> tuple[int, int, int, int] | None:
    """The block of the library's own product for `problem` on `target`, or None where the kernel's default stands."""
    if not isinstance(target, Apple):
        return None
    m, n, _ = problem.shape
    return APPLE_SMALL if m * n <= APPLE_SMALL_ELEMENTS else APPLE_LARGE


def sparse_refusal(problem: Problem, target: Target) -> str | None:
    names = ", ".join(name_of(d) for d in problem.dtypes)
    if bf16 in problem.dtypes:
        return f"our device backends have no bf16 yet, got {names}"
    if not set(problem.dtypes) <= {f16, f32, f64}:
        return f"our sparse kernels take f16, f32 and f64, got {names}"
    if f64 in problem.dtypes and not target.has(Feature.FLOAT64):
        return f"our sparse kernels need FLOAT64 for {names}; {target.arch} lacks it"
    if not all(widens_to(dtype, problem.dtypes[2]) for dtype in problem.dtypes[:2]):
        return f"our sparse kernels need both inputs to convert losslessly to the output dtype, got {names}"
    return None


class OursSpmv(_KernelVersion, SpmvCandidate):
    """A thread to a row, or a warp to a row when the average row is at least a warp long, and one atomic add per
    entry for `Coo`. On the ten matrices of `experiments/sparse_bench.py` the rule picked the faster of the two
    kernels every time."""

    name, op, origin = "ours", Op.SPMV, Origin.OURS
    guarantees = frozenset({Reproducibility.NATIVE, Reproducibility.REPEATABLE})

    def refusal(self, problem: Problem, target: Target) -> str | None:
        if reason := sparse_refusal(problem, target):
            return reason
        if problem.layout == "Coo" and problem.contract.reproducibility is Reproducibility.REPEATABLE:
            return "our COO float atomics add in any order and are not bitwise deterministic under REPEATABLE"
        if problem.layout == "Coo" and problem.dtypes[2] == f16:
            return "our COO kernel needs atomic.add, which has no f16 output support yet"
        return None

    def run(self, problem: Problem, operands: SpmvOperands, stream: Stream) -> None:
        rows, _, entries = problem.shape
        target = default_device().target
        if target.has(Feature.WARP_SHUFFLE) and entries >= rows * target.warp_size:
            self._warp(problem, operands, stream)
        else:
            self._thread(problem, operands, stream)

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
                launch=Items(problem.shape[0] * default_device().target.warp_size),
            )


class OursSpmvThread(OursSpmv):
    name, contender = "ours:thread", True

    def run(self, problem: Problem, operands: SpmvOperands, stream: Stream) -> None:
        self._thread(problem, operands, stream)


class OursSpmvWarp(OursSpmv):
    name, contender = "ours:warp", True

    def refusal(self, problem: Problem, target: Target) -> str | None:
        return super().refusal(problem, target) or (
            None if target.has(Feature.WARP_SHUFFLE) else "our warp SpMV needs WARP_SHUFFLE"
        )

    def run(self, problem: Problem, operands: SpmvOperands, stream: Stream) -> None:
        self._warp(problem, operands, stream)


class OursSpmm(_KernelVersion, SpmmCandidate):
    name, op, origin = "ours", Op.SPMM, Origin.OURS

    def refusal(self, problem: Problem, target: Target) -> str | None:
        if problem.layout == "NM":
            return "our spmm takes the row formats, and a 2:4 NM matrix runs on ours:nm24"
        if reason := sparse_refusal(problem, target):
            return reason
        return "our spmm takes the row formats: Coo has no row to own its entries" if problem.layout == "Coo" else None

    def run(self, problem: Problem, operands: SpmmOperands, stream: Stream) -> None:
        if isinstance(operands.matrix, Coo | NM):
            raise TypeError("Coo and NM were refused above")
        with stream:
            spmm(operands.matrix, operands.x, operands.out)


class OursSpmmNm(_KernelVersion, SpmmCandidate):
    """The 2:4 structured sparse product on the sparse tensor cores (`mma.sp`), `krn.lang.nv.nm_matmul`: an NM matrix
    times a dense matrix of its dtype, f32 accumulators and an f32 result, on NVIDIA devices from sm_80 up."""

    name, op, origin = "ours:nm24", Op.SPMM, Origin.OURS

    def library_version(self) -> str:
        return _nm_version()

    def refusal(self, problem: Problem, target: Target) -> str | None:
        if problem.layout != "NM":
            return f"ours:nm24 takes a 2:4 NM matrix, not {problem.layout}"
        if reason := sparse_unit_refusal(target):
            return reason
        if problem.dtypes[0] not in (f16, bf16) or len(set(problem.dtypes[:2])) != 1:
            names = ", ".join(name_of(d) for d in problem.dtypes[:2])
            return f"the 2:4 product takes f16 or bf16 operands of one dtype, got {names}"
        if problem.dtypes[2] is not f32:
            return f"the 2:4 product writes f32, got {name_of(problem.dtypes[2])}"
        if problem.shape[3] % 8:
            return f"the 2:4 product tiles the columns of b by 8, so {problem.shape[3]} columns do not fit"
        return None

    def capturable(self, problem: Problem, operands: SpmmOperands | None) -> bool:
        return operands is None or (isinstance(operands.matrix, NM) and loaded(operands.matrix, problem.shape[3]))

    def run(self, problem: Problem, operands: SpmmOperands, stream: Stream) -> None:
        if not isinstance(operands.matrix, NM):
            raise TypeError("the 2:4 product was refused every matrix that is not NM")
        with stream:
            nm_matmul(operands.matrix, operands.x, out=operands.out)


CANDIDATES = [Ours(), OursSpmv(), OursSpmm(), OursSpmvThread(), OursSpmvWarp(), OursSpmmNm()]
