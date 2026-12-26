from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from math import prod

from ..._internals.arithmetic import ceildiv
from ...constants import TILE_SIDE
from ...errors import TargetError
from ...facts.targets import AMD, NV, Intel
from ...frontend.memory import Matrix, Tensor
from ...lang.nv import cublas
from ...layout import product_shape
from ...types.numbers.floating import acc, name_of
from ..candidates import STACKED
from ..general import General
from ..routes import Work, seconds
from ..tiles import launches, takes_whole_tiles
from . import kernels
from .arguments import call_place

DEPTH = 16
SIDE = 32
WHOLE = (TILE_SIDE, TILE_SIDE, 128)
WIDEST = 128
LONG = 4096
SHORTEST_RUN = 256
UNIT_BLOCKS = 8


def fitted(a: Tensor, b: Tensor) -> tuple[int, int, int]:
    """The rows, columns and depth of the tile of a stack of products of `a` and `b`.

    Where each core has a unit that multiplies whole tiles of operands as they lie, it is one such tile over 128 of the
    depth. Elsewhere it is 32 by 32 by 32 cut to the matrices, its columns widened while it holds 1,024 values, and 16
    deep on NVIDIA: 64 products of 256 cubed in float32 took 0.97 of the time 32 deep on an M4 Pro and 1.15 on an RTX
    3090 (2026-12-26). A tile of 256 values is too small for a matrix unit: one product of 1,024 cubed in float16 took
    559 us against 50 on an RTX 5080, 9,077 against 656 on an M4 Pro and 1,551 against 45 in whole tiles on an M5 Ultra
    (2026-12-22). A tile larger than the matrices is work for nothing: 1,024 products of 1 by 1,024 and 1,024 by 1 on a
    CPU, whose block is one lane, took 3.4 ms in 16 by 16 tiles against 0.20 fitted. A tile has `WIDEST` columns at
    most: 1 by 1,024 by 4,096 in float16, the second operand stored by column, took an RTX 4090 745 us in 1,024 columns
    and 61 in 128, and the 32 KB an Apple GPU's block shares do not hold 1,024 (2026-12-23).

    An AMD or Intel GPU takes 64 rows: 128 products of 512 by 1,024 by 512 took an R9700 12.4 ms in 32 and 10.0 so, and
    an Arc B70 10.9 and 6.3, 32 of the depth at a time. No more such blocks than units leave most of each idle: 256
    cubed took 9.9 us in 16 by 16 by 32 and 10.9 so. A column then takes 32 rows, since 16 threads fill half a wave:
    1,000 squared by a vector took 42 us in 64 by 16, 54 in 16 by 32 and 30 in 32 by 32 (2026-12-26)."""
    (*stack, rows, inner), cols, target = a.shape, b.shape[-1], a.device.target
    if takes_whole_tiles(target, a.dtype) and all(each.layout.unit_axis in (1, 2) for each in (a, b)):
        return WHOLE
    side, held, depth = SIDE, SIDE * SIDE, DEPTH if isinstance(target, NV) else 2 * DEPTH
    if isinstance(target, AMD | Intel):
        few = prod(stack) * large_blocks(rows, cols) <= target.units
        side, held = (DEPTH if cols >= DEPTH else SIDE, DEPTH * DEPTH) if few else (2 * SIDE, 2 * SIDE * SIDE)
        depth = 2 * DEPTH if few or isinstance(target, Intel) else DEPTH
    high = min(side, 1 << (rows - 1).bit_length())
    wide = min(held // high, WIDEST, 1 << (cols - 1).bit_length())
    return high, wide, min(depth, 1 << (inner - 1).bit_length())


def large_blocks(rows: int, cols: int) -> int:
    """The blocks of 64 by 32 that cover a product."""
    return ceildiv(rows, 2 * SIDE) * ceildiv(cols, SIDE)


def _stack_costs(a: Tensor, b: Tensor, out: Tensor, alpha: float = 1.0, beta: float = 0.0) -> Mapping[str, float]:
    """The seconds of each measured body of a stack of products."""
    rows, inner = a.shape[-2:]
    work = Work.stack(prod(a.shape[:-2]), rows, inner, b.shape[-1])
    return seconds(a.device.adapter, "stacked", name_of(a.dtype), work)


@partial(General, costs=_stack_costs)
def stacked(a: Tensor, b: Tensor, out: Tensor, alpha: float = 1.0, beta: float = 0.0) -> None:
    """Tile all matrices in one launch. The leading axes collapse into a batch view."""
    batches = prod(a.shape[:-2])
    rows, inner = a.shape[-2:]
    cols = b.shape[-1]
    left, right = a.reshape(batches, rows, inner), b.reshape(batches, inner, cols)
    result = out.reshape(batches, rows, cols)
    high, wide, step = fitted(left, right)
    count = batches * ceildiv(rows, high) * ceildiv(cols, wide)
    for first, grid in launches(count, a.device.adapter.limits.max_grid):
        kernels.batched_matmul[grid, high, wide, step](
            left, right, result, first, alpha, beta, scaled=alpha != 1, added=beta != 0
        )


def depth_runs(a: Matrix, b: Matrix, out: Matrix) -> Callable[[], None]:
    """The product of two matrices on an AMD or Intel GPU, a deep one as the sum of a stack of products, one for each
    equal run of the depth.

    The runs give each unit `UNIT_BLOCKS`. A block a tile of a small output walks the depth alone while other units
    idle: 1 by 1,048,576 by 1 took an R9700 11.7 ms so and 0.10 in 256 runs, and an Arc B70 17.6 and 0.10. Four times
    the blocks gained nothing (2026-12-26)."""
    device, (m, k), n = out.device, a.shape, b.shape[1]
    blocks = UNIT_BLOCKS * device.target.units // max(1, large_blocks(m, n))
    if k < LONG or blocks < 2:
        high, wide, step = fitted(a, b)
        return partial(kernels.matmul_tiles, a, b, out, bm=high, bn=wide, bk=step)
    runs = min(blocks, k // SHORTEST_RUN)
    length = k // runs
    left = k - runs * length
    sums = device._empty(acc(a.dtype), runs + (left > 0), m, n)

    def stack(first: int, count: int, inner: int) -> tuple[Tensor, Tensor, Tensor]:
        (down, along), (deep, across), plane = a.view.byte_strides, b.view.byte_strides, sums.view.byte_strides
        return (
            _planes(a, (count, m, inner), (inner * along, down, along), first * length * along),
            _planes(b, (count, inner, n), (inner * deep, deep, across), first * length * deep),
            _planes(sums, (count, m, n), plane, first * plane[0]),
        )

    parts = [stack(0, runs, length), *([stack(runs, 1, left)] if left else ())]

    def run() -> None:
        for each in parts:
            stacked(*each)
        kernels.runs_added(sums, out)

    return run


def _planes(source: Tensor, shape: tuple[int, ...], strides: tuple[int, ...], start: int = 0) -> Tensor:
    """Elements of `source` as a stack of matrices, from the byte `start` of its view."""
    view = source.view
    return source._alias(replace(view, shape=shape, byte_strides=strides, byte_offset=view.byte_offset + start))


@stacked.on(NV, library=True)
def cublas_batch(a: Tensor, b: Tensor, out: Tensor, alpha: float = 1.0, beta: float = 0.0) -> None:
    """cuBLAS's strided batch."""
    cublas.multiply(a, b, out, a.device.launch_stream(), alpha, beta)


def stacks(a: Tensor, b: Tensor, out: Tensor | None, alpha: float = 1.0, beta: float = 0.0) -> Tensor:
    """Enqueue one batched product over the leading axes the operands share.

    The result is `alpha a @ b`, and `beta` times what `out` held where it is given."""
    device, _ = call_place(a, b, out)
    shape = product_shape(a, b, out)
    dtype = out.dtype if out is not None else a.dtype
    if a.dtype is not b.dtype or a.dtype not in STACKED or dtype not in (a.dtype, acc(a.dtype)):
        raise TargetError(
            f"a product of {name_of(a.dtype)} and {name_of(b.dtype)} stacks into {name_of(dtype)}",
            device.target.arch,
            "batched operands must share float16, bfloat16, float32 or float64 "
            "and use their input or accumulator dtype for output",
            "convert the operands or choose a matching output dtype",
        )
    result = out if out is not None else device._empty(a.dtype, *shape)
    if all(shape):
        stacked(a, b, result, alpha, beta)
    return result
