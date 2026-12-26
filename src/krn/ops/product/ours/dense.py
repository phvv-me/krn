from collections.abc import Callable
from dataclasses import replace

from ...._internals.arithmetic import ceildiv
from ....compiler.contract import Reproducibility
from ....facts.targets import CPU, NV, Apple, Dtype, Feature, Target
from ....frontend.geometry import Tiles
from ....frontend.tensor import Tensor
from ....runtime.api import Device, Stream, current_stream
from ....runtime.factories import empty
from ....runtime.held import HeldMap
from ....runtime.settings import configure, current_settings
from ....types.numbers.floating import FloatingPoint, bf16, f16, f32, f64, name_of
from ...candidates import EIGHT, Epilogue, MatmulCandidate, Op, Operands, Origin, Problem
from ...tiles import takes_whole_tiles
from ..kernels import PRODUCT_TILE, matmul_epilogue
from . import version

FLAGS = {
    Epilogue.NONE: {},
    Epilogue.BIAS: {"biased": True},
    Epilogue.RELU: {"relu": True},
    Epilogue.GELU: {"gelu": True},
    Epilogue.BIAS_RELU: {"biased": True, "relu": True},
    Epilogue.BIAS_GELU: {"biased": True, "gelu": True},
    Epilogue.SILU: {"silu": True},
}

_EMPTY_BIAS: HeldMap[tuple[Device, type[FloatingPoint]], Tensor] = HeldMap()

APPLE_LARGE = (64, 64, 16, 128)

APPLE_SMALL = (32, 32, 32, 128)

APPLE_SMALL_ELEMENTS = 256 * 256

APPLE_SKINNY = (16, 32, 32, 64)

APPLE_TILES = (64, 64, 128, 128)

APPLE_ROW_TILES = (32, 128, 128, 128)

BIAS_ELEMENTS = 4096

BYTES = (64, 64, 32, 128)

STEP = 8


class Ours(MatmulCandidate):
    name, op, origin = "ours", Op.MATMUL, Origin.OURS
    guarantees = frozenset({Reproducibility.NATIVE, Reproducibility.REPEATABLE})

    @staticmethod
    def _apple(target: Apple, problem: Problem, *, in_place: bool) -> tuple[int, int, int, int]:
        """The block of a product on an Apple GPU.

        Where each core has a matrix unit that takes the operands `in_place`, a block gives each of its four SIMD
        groups a 32 by 32 tile: 116 TOPS at 4,096 cubed on an M5 against 26 to 29 for the 8 by 8 blocks. A result of
        up to 32 rows lies in one row of tiles, 73 us against 204 for 1 by 4,096 over 4,096 (2026-12-22).

        Other results of up to 16 rows take blocks of 16 by 32. Blocks of 8 by 64 took 18.5 us for a 4 by 4 product and
        467 for 8 rows over 4,096 by 4,096, and these take 5.5 and 164 (2026-12-22)."""
        m, n, _ = problem.shape
        if in_place and takes_whole_tiles(target, problem.dtypes[0], problem.contract):
            return APPLE_ROW_TILES if m <= APPLE_ROW_TILES[0] else APPLE_TILES
        if m <= APPLE_SKINNY[0]:
            return APPLE_SKINNY
        return APPLE_SMALL if m * n <= APPLE_SMALL_ELEMENTS else APPLE_LARGE

    @staticmethod
    def _no_bias(device: Device, dtype: type[FloatingPoint]) -> Tensor:
        """The bias tensor of a product with none, which the kernel never reads, made once a device and type.

        Making it took 27 of the 49 us a call of this product cost over a launch at 256 cubed (2026-11-30)."""
        if (held := _EMPTY_BIAS.get(key := (device, dtype))) is None:
            held = _EMPTY_BIAS.setdefault(key, empty((BIAS_ELEMENTS,), dtype, device))
        return held

    @staticmethod
    def _schedule(target: Target, problem: Problem, *, in_place: bool = True) -> tuple[int, int, int, int] | None:
        """The block of the product, or None where the kernel's own 16 by 16 by 8 tile stands.

        A CPU block computes its whole tile, so there the tile is no larger than the output: one row by one column
        over 524,288 computed 256 dot products in 7,741 us on 18 Grace cores against 331 for a tile of its own, and
        10,000 squared by a vector took 6,187 us against 1,865 (2026-12-08). An empty output keeps the kernel's
        tile, since no tile has an extent of 0. Its threads are 0, which leaves the launch of such a tile to the
        kernel. A product of one element reads 6.2 us with its fitted tile against 5.9 with the kernel's own.

        in_place: whether each operand has an axis whose elements are adjacent, so that a unit may read it where it
        lies. Any other operand is staged in shared memory, which holds no stage as deep as such a unit's tile."""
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
        return Ours._apple(target, problem, in_place=in_place) if isinstance(target, Apple) else None

    @staticmethod
    def blocks(target: Target, problem: Problem) -> int:
        """The blocks the product launches, one a tile of its output.

        The tile is `_schedule`'s, else the kernel's own. A route's rule reads the count beside the compute units of
        the device."""
        m, n, _ = problem.shape
        high, wide, *_ = Ours._schedule(target, problem) or (PRODUCT_TILE, PRODUCT_TILE)
        return ceildiv(m, high) * ceildiv(n, wide)

    def library_version(self) -> str:
        return version.own()

    def prepare(self, problem: Problem, operands: Operands, stream: Stream) -> Callable[[], None]:
        """The launch of this product, with its empty bias, tile sizes and geometry made once.

        The call it returns takes no argument and enqueues the kernel under the problem's contract, whatever the scope
        asks for by then."""
        a, b, out, device = operands.a, operands.b, operands.out, stream.device
        contract = problem.contract
        bias = operands.bias or self._no_bias(stream.device, out.dtype)
        flags: dict[str, bool | int] = dict(FLAGS[problem.epilogue])
        launch = None
        in_place = a.layout.unit_axis is not None and b.layout.unit_axis is not None
        if (schedule := self._schedule(device.target, problem, in_place=in_place)) is not None:
            rows, cols, step, threads = schedule
            flags |= {"bm": rows, "bn": cols, "bk": step}
            launch = replace(Tiles(out.shape, (rows, cols)).blocks, threads=threads) if threads else None

        def enqueue() -> None:
            matmul_epilogue(a, b, bias, out, launch=launch, **flags)

        def run() -> None:
            numerics = current_settings().numerics
            kept = (numerics.reproducibility, numerics.invariance) == (contract.reproducibility, contract.invariance)
            if kept and (current_stream.get() or device.default_stream) is stream:
                return enqueue()
            with stream, configure(reproducibility=contract.reproducibility, invariance=contract.invariance):
                enqueue()

        return run

    def refusal(self, problem: Problem, target: Target) -> str | None:
        """Why the kernel cannot take `problem`: it multiplies two operands of one type into that type or f32.

        A GPU takes bf16 where it holds such values, and a CPU rounds them in software."""
        takes_bf16 = isinstance(target, CPU) or Dtype.BF16 in target.storage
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
