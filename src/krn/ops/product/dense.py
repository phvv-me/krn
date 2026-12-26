"""krn's own kernel for the product of two matrices: the tile of a block, and the launch."""

from collections.abc import Callable
from dataclasses import replace

from ..._internals.arithmetic import ceildiv
from ...facts.targets import AMD, CPU, NV, Apple, Dtype, Feature, Intel, Target
from ...frontend.geometry import Tiles
from ...runtime.api import Stream, current_stream
from ...types.numbers.floating import bf16, f16, f32, f64, name_of
from ..candidates import EIGHT, Compute, Declined, Operands, Problem
from ..tiles import takes_whole_tiles
from .kernels import PRODUCT_TILE, matmul_tiles

type Tile = tuple[int, int, int, int]

APPLE_LARGE = (64, 64, 16, 128)
APPLE_SMALL = (32, 32, 32, 128)
SMALL_ELEMENTS = 256 * 256
APPLE_SKINNY = (16, 32, 32, 64)
APPLE_TILES = (64, 64, 128, 128)
APPLE_ROW_TILES = (32, 128, 128, 128)
AMD_LARGE = (64, 32, 16, 0)
INTEL_LARGE = (64, 32, 32, 0)
DEEP_SMALL = (16, 16, 32, 0)
BYTES = (64, 64, 32, 128)
STEP = 8


def _apple(target: Apple, problem: Problem, *, in_place: bool) -> Tile:
    """The tile of a product on an Apple GPU.

    Where each core has a matrix unit that takes the operands `in_place`, a block gives each of its four SIMD groups a
    32 by 32 tile: 116 TOPS at 4,096 cubed on an M5 against 26 to 29 for the 8 by 8 blocks. A result of up to 32 rows
    lies in one row of tiles, 73 us against 204 for 1 by 4,096 over 4,096 (2026-12-22).

    Other results of up to 16 rows take blocks of 16 by 32. Blocks of 8 by 64 took 18.5 us for a 4 by 4 product and
    467 for 8 rows over 4,096 by 4,096, and these take 5.5 and 164 (2026-12-22)."""
    m, n, _ = problem.shape
    if in_place and takes_whole_tiles(target, problem.dtypes[0]):
        return APPLE_ROW_TILES if m <= APPLE_ROW_TILES[0] else APPLE_TILES
    if m <= APPLE_SKINNY[0]:
        return APPLE_SKINNY
    return APPLE_SMALL if m * n <= SMALL_ELEMENTS else APPLE_LARGE


def _deep(target: AMD | Intel, problem: Problem) -> Tile:
    """The tile of a product on an AMD or Intel GPU, 16 or 32 of the depth at a time.

    8 at a time left most of each wait for memory unused: 2,048 cubed in float16 took an R9700 6,075 us and an Arc B70
    35,625 against 995 and 1,905 in the large tile. A small result has too few large blocks to fill the device: 256
    cubed took 20 us in the kernel's own tile, 9.9 in the small one and 10.9 in the large (2026-12-26)."""
    m, n, _ = problem.shape
    if m * n <= SMALL_ELEMENTS:
        return DEEP_SMALL
    return AMD_LARGE if isinstance(target, AMD) else INTEL_LARGE


def _tile(target: Target, problem: Problem, *, in_place: bool = True) -> Tile | None:
    """The rows, columns, depth and threads of a block, or None where the kernel's own 16 by 16 by 8 tile stands.

    A CPU block computes its whole tile, so there the tile is no larger than the output: one row by one column over
    524,288 computed 256 dot products in 7,741 us on 18 Grace cores against 331 for a tile of its own, and 10,000
    squared by a vector took 6,187 us against 1,865 (2026-12-08). Its threads are 0, which leaves the launch of such a
    tile to the kernel.

    in_place: whether each operand has an axis whose elements are adjacent, so that a unit may read it where it lies.
    Any other operand is staged in shared memory, which holds no stage as deep as such a unit's tile."""
    dtype, (m, n, _) = problem.dtypes[0], problem.shape
    if dtype in EIGHT:
        return BYTES
    if isinstance(target, NV) and dtype is bf16 and (depth := target.matrix_depth(Dtype.BF16, Dtype.BF16)):
        return PRODUCT_TILE, PRODUCT_TILE, depth, target.warp_size
    if isinstance(target, CPU) and 0 < min(m, n) < PRODUCT_TILE:
        return min(m, PRODUCT_TILE), min(n, PRODUCT_TILE), STEP, 0
    if isinstance(target, AMD | Intel):
        return _deep(target, problem)
    return _apple(target, problem, in_place=in_place) if isinstance(target, Apple) else None


def blocks(target: Target, problem: Problem) -> int:
    """The blocks the product launches, one a tile of its output."""
    m, n, _ = problem.shape
    high, wide, *_ = _tile(target, problem) or (PRODUCT_TILE, PRODUCT_TILE)
    return ceildiv(m, high) * ceildiv(n, wide)


def _refuse(target: Target, problem: Problem) -> None:
    """Refuse what the kernel cannot take: it multiplies two operands of one type into that type or f32."""
    a, b, out = problem.dtypes
    if problem.precision is not Compute.EXACT:
        raise Declined(f"krn's own product has no {problem.precision} precision")
    if a is f64 and Feature.FLOAT64 not in target.features:
        raise Declined(f"a float64 product needs float64 arithmetic, which {target.arch} lacks: use float32 operands")
    names = ", ".join(name_of(dtype) for dtype in problem.dtypes)
    if a is not b or a not in (*EIGHT, f16, bf16, f32, f64) or out not in (a, f32) or (a is f64) != (out is f64):
        raise Declined(f"a product takes two operands of one 8-bit, half, f32 or f64 type into it or f32, got {names}")
    if a is bf16 and not isinstance(target, CPU) and Dtype.BF16 not in target.storage:
        raise Declined(f"{target.arch} holds no bfloat16 values, got {names}")


def prepare(operands: Operands, problem: Problem, stream: Stream | None) -> Callable[[], None]:
    """The launch of a product, its tile and geometry worked out once."""
    a, b, out = operands.a, operands.b, operands.out
    device = out.device
    _refuse(device.target, problem)
    sizes, launch = {}, None
    in_place = a.layout.unit_axis is not None and b.layout.unit_axis is not None
    if (tile := _tile(device.target, problem, in_place=in_place)) is not None:
        rows, cols, step, threads = tile
        sizes = {"bm": rows, "bn": cols, "bk": step}
        launch = replace(Tiles(out.shape, (rows, cols)).blocks, threads=threads) if threads else None

    def run() -> None:
        if stream is None or (current_stream.get() or device.default_stream) is stream:
            matmul_tiles(a, b, out, launch=launch, **sizes)
            return
        with stream:
            matmul_tiles(a, b, out, launch=launch, **sizes)

    return run
