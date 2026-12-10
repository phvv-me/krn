from collections.abc import Callable
from dataclasses import replace
from functools import cache
from hashlib import sha256
from pathlib import Path
from weakref import WeakKeyDictionary

from ..compiler.contract import Reproducibility
from ..facts.targets import CPU, NV, Apple, Dtype, Feature, Target
from ..frontend.geometry import Items, Tiles
from ..frontend.tensor import Tensor
from ..la.sparse import NM, Coo, clear, spmm, spmv, spmv_coo, spmv_vector
from ..lang.nv import loaded, nm_matmul, sparse_unit_refusal
from ..runtime.api import Device, Stream, current_stream, default_device
from ..types.numbers.floating import FloatingPoint, bf16, f16, f32, f64, name_of, widens_to
from .candidates import (
    EIGHT,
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
from .lib_kernels import PRODUCT_TILE, matmul_epilogue

FLAGS = {
    Epilogue.NONE: {},
    Epilogue.BIAS: {"biased": True},
    Epilogue.RELU: {"relu": True},
    Epilogue.GELU: {"gelu": True},
    Epilogue.BIAS_RELU: {"biased": True, "relu": True},
    Epilogue.BIAS_GELU: {"biased": True, "gelu": True},
    Epilogue.SILU: {"silu": True},
}


@cache
def _digest(*names: str) -> str:
    root = Path(__file__).parent
    return sha256(b"".join((root / name).read_bytes() for name in names)).hexdigest()[:16]


@cache
def _kernel_version() -> str:
    return _digest("lib_ours.py", "lib_kernels.py", "../la/sparse.py")


@cache
def _nm_version() -> str:
    return _digest("../lang/nv/__init__.py", "../la/sparse.py", "../_internals/nvvm/sparse_mma.py")


_EMPTY_BIAS: WeakKeyDictionary[Device, dict[type[FloatingPoint], Tensor]] = WeakKeyDictionary()
# Apple blocks as (rows, columns, K step, threads), from the sweeps of product-schedules.md#apple-schedules.
APPLE_LARGE = (64, 64, 16, 128)
APPLE_SMALL = (32, 32, 32, 128)
APPLE_SMALL_ELEMENTS = 256 * 256
# At most 8 rows: the 64 by 64 block did 64 times a one-row product's work, 9.7 ms in bfloat16 against 4.0 (2026-12-07).
APPLE_SKINNY = (8, 64, 32, 64)
# A launch that passes a tensor of one element costs 15 us more on the M4 Pro than one of 4,096 (2026-11-30).
BIAS_ELEMENTS = 4096
# A float of 8 bits takes the leaderboard's written schedule (L1_001_square_matmul/_krn.py): its instruction is 32 deep.
BYTES = (64, 64, 32, 128)
# The K step of the kernel's own tile, kept by a tile narrowed to its output: 1,000 squared by a vector took 31.1 us
# on 18 Grace cores at a step of 8 against 37.8 at 32 (2026-12-08).
STEP = 8


class _KernelVersion:
    def library_version(self) -> str:
        return _kernel_version()


class Ours(_KernelVersion, MatmulCandidate):
    name, op, origin = "ours", Op.MATMUL, Origin.OURS
    guarantees = frozenset({Reproducibility.NATIVE, Reproducibility.REPEATABLE})

    @staticmethod
    def _apple(m: int, n: int) -> tuple[int, int, int, int]:
        """The block of a product of `m` rows by `n` columns on an Apple GPU."""
        if m <= APPLE_SKINNY[0]:
            return APPLE_SKINNY
        return APPLE_SMALL if m * n <= APPLE_SMALL_ELEMENTS else APPLE_LARGE

    @staticmethod
    def _no_bias(device: Device, dtype: type[FloatingPoint]) -> Tensor:
        """The bias tensor of a product with none, which the kernel never reads, made once a device and type.

        Making it took 27 of the 49 us a call of this product cost over a launch at 256 cubed (2026-11-30)."""
        held = _EMPTY_BIAS.setdefault(device, {})
        if dtype not in held:
            held[dtype] = device._empty(dtype, BIAS_ELEMENTS)
        return held[dtype]

    @staticmethod
    def _schedule(target: Target, problem: Problem) -> tuple[int, int, int, int] | None:
        """The block of the product, or None where the kernel's own 16 by 16 by 8 tile stands.

        A CPU block computes its whole tile, so there the tile is no larger than the output: one row by one column
        over 524,288 computed 256 dot products in 7,741 us on 18 Grace cores against 331 for a tile of its own, and
        10,000 squared by a vector took 6,187 us against 1,865 (2026-12-08). An empty output keeps the kernel's
        tile, since no tile has an extent of 0. Its threads are 0, which leaves the launch of such a tile to the
        kernel. A product of one element reads 6.2 us with its fitted tile against 5.9 with the kernel's own."""
        if problem.dtypes[0] in EIGHT:
            return BYTES
        if (
            isinstance(target, NV)
            and problem.dtypes[0] is bf16
            and (depth := target.matrix_depth(Dtype.BF16, Dtype.BF16))
        ):
            return PRODUCT_TILE, PRODUCT_TILE, depth, target.warp_size
        m, n, _ = problem.shape
        if isinstance(target, CPU) and 0 < min(m, n) < PRODUCT_TILE:
            return min(m, PRODUCT_TILE), min(n, PRODUCT_TILE), STEP, 0
        return Ours._apple(m, n) if isinstance(target, Apple) else None

    def prepare(self, problem: Problem, operands: Operands, stream: Stream) -> Callable[[], None]:
        """The launch of this product, with its empty bias, tile sizes and geometry made once.

        The call it returns takes no argument and enqueues the kernel."""
        a, b, out, device = operands.a, operands.b, operands.out, stream.device
        bias = operands.bias or self._no_bias(stream.device, out.dtype)
        flags: dict[str, bool | int] = dict(FLAGS[problem.epilogue])
        launch = None
        if (schedule := self._schedule(stream.device.target, problem)) is not None:
            rows, cols, step, threads = schedule
            flags |= {"bm": rows, "bn": cols, "bk": step}
            launch = replace(Tiles(out.shape, (rows, cols)).blocks, threads=threads) if threads else None

        def enqueue() -> None:
            matmul_epilogue(a, b, bias, out, launch=launch, **flags)

        def run() -> None:
            if (current_stream.get() or device.default_stream) is stream:
                return enqueue()
            with stream:
                enqueue()

        return run

    def refusal(self, problem: Problem, target: Target) -> str | None:
        """Why the kernel cannot take `problem`: it multiplies two operands of one type into that type or f32.

        CPU and Apple take bf16, as do NVIDIA targets with a native bf16 matrix product."""
        takes_bf16 = isinstance(target, (Apple, CPU)) or (
            isinstance(target, NV) and target.matrix_depth(Dtype.BF16, Dtype.BF16) is not None
        )
        taken = (*sorted(EIGHT, key=name_of), f16, *((bf16,) if takes_bf16 else ()), f32, f64)
        a, b, out = problem.dtypes
        if a != b or a not in taken or out not in (a, f32) or (a == f64) != (out == f64):
            names = [name_of(d) for d in taken]
            return (
                "our matmul_epilogue kernel multiplies two operands of one type into that type or f32, the type one of "
                f"{', '.join(names[:-1])} or {names[-1]}; got {', '.join(name_of(d) for d in problem.dtypes)}"
            )
        if problem.dtypes[0] == f64 and Feature.FLOAT64 not in target.features:
            return (
                f"our float64 matmul needs float64 arithmetic, which {target.arch} lacks; "
                "use float32 operands, or a target with float64 (the CPU or an NVIDIA device)"
            )
        return None

    def run(self, problem: Problem, operands: Operands, stream: Stream) -> None:
        self.prepare(problem, operands, stream)()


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
