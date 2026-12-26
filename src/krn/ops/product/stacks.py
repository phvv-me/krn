from collections.abc import Mapping
from functools import partial
from math import prod

from ..._internals.arithmetic import ceildiv
from ...constants import TILE_SIDE
from ...errors import TargetError
from ...facts.targets import NV
from ...frontend.memory import Tensor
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


def fitted(a: Tensor, b: Tensor) -> tuple[int, int, int]:
    """The rows, columns and depth of the tile of a stack of products of `a` and `b`.

    Where each core has a unit that multiplies whole tiles of operands as they lie, it is one such tile over 128 of the
    depth. Elsewhere it is 32 by 32 by 16 cut to the matrices, its columns widened while it holds 1,024 values. A tile
    of 256 values is too small for a matrix unit: one product of 1,024 cubed in float16 took 559 us against 50 on an
    RTX 5080, 9,077 against 656 on an M4 Pro and 1,551 against 45 in whole tiles on an M5 Ultra (2026-12-22). A tile
    larger than the matrices is work for nothing: 1,024 products of 1 by 1,024 and 1,024 by 1 on a CPU, whose block is
    one lane, took 3.4 ms in 16 by 16 tiles against 0.20 fitted. A tile has `WIDEST` columns at most: 1 by 1,024 by
    4,096 in float16, the second operand stored by column, took an RTX 4090 745 us in 1,024 columns and 61 in 128,
    and the 32 KB an Apple GPU's block shares do not hold 1,024 (2026-12-23)."""
    (_, rows, inner), cols = a.shape, b.shape[2]
    if takes_whole_tiles(a.device.target, a.dtype) and all(each.layout.unit_axis in (1, 2) for each in (a, b)):
        return WHOLE
    high = min(SIDE, 1 << (rows - 1).bit_length())
    wide = min(SIDE * SIDE // high, WIDEST, 1 << (cols - 1).bit_length())
    return high, wide, min(DEPTH, 1 << (inner - 1).bit_length())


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
