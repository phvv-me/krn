"""Matrix-unit warp products of stored 16-row half-precision blocks read from global memory."""

from ... import Kernel, Matrix, Vector, block, kernel, shared_array, static_assert
from ...la.sparse.rows import Bsr
from ...types import Integer, bf16, f16, f32, fp, u32
from ..staging import stage_columns
from .fragments import bfloats, halves, word
from .instructions import movmatrix


@kernel
def fragment[F: fp](values: Vector[F], base: u32) -> tuple[u32, u32, u32, u32]:
    """Read a lane's four words of a row-major 16 by 16 tile."""
    return (
        word(values[base], values[base + 1]),
        word(values[base + 128], values[base + 129]),
        word(values[base + 8], values[base + 9]),
        word(values[base + 136], values[base + 137]),
    )


@kernel
def transposed[F: fp](b: Matrix[F], key: u32, col: u32, end: u32) -> tuple[u32, u32]:
    """Transpose two 8 by 8 fragments, clamping the unused output columns."""
    i, j = min(col, end), min(col + 1, end)
    return (
        movmatrix(word(b[key, i], b[key, j])),
        movmatrix(word(b[key + 8, i], b[key + 8, j])),
    )


@kernel
def store[F: fp](c: Matrix[F], row: u32, col: u32, sums: list[f32]) -> None:
    for j, value in enumerate(sums):
        column = col + j % 2
        if column < c.shape[1]:
            c[row + j // 2 * 8, column] = value


@kernel
def merge[I: Integer](partial: Vector[f32], base: I, parts: int) -> list[f32]:
    """Sum one output fragment across warp partitions."""
    total = [partial[base + j * (parts * 32)] for j in range(4)]
    for other in range(1, parts):
        total = [total[j] + partial[base + j * (parts * 32) + u32(other) * 32] for j in range(4)]
    return total


@kernel
def combine[F: fp](c: Matrix[F], sums: list[f32], parts: int, panels: int) -> None:
    tid = block.thread_rank()
    lane, part = tid % 32, tid // 32
    group, row = lane // 4, block.index().x
    first = block.index().y * (panels * 8) + 2 * (lane % 4)
    if parts == 1:
        for i in [j for j in range(panels)]:
            store(c, row * 16 + group, first + i * 8, [sums[4 * i + j] for j in range(4)])
    else:
        partial = shared_array(f32, parts * panels * 128)
        stage_columns(partial, sums)
        block.sync()
        for panel in range(part, u32(panels), parts):
            base = u32(panel) * (parts * 128) + lane
            total = merge(partial, base, parts)
            store(c, row * 16 + group, first + u32(panel) * 8, total)


@kernel
def accumulate[F: fp](
    a: Bsr[F], b: Matrix[F], product: Kernel[..., tuple[f32, f32, f32, f32]], parts: int, panels: int
) -> list[f32]:
    """Split stored tiles across warps and combine FP32 fragments before rounding."""
    static_assert(parts > 0 and panels > 0, "a product needs warp and column partitions")
    tid = block.thread_rank()
    lane, part = tid % 32, tid // 32
    group, pair = lane // 4, 2 * (lane % 4)
    row = block.index().x
    first = block.index().y * (panels * 8) + pair
    end = b.shape[1] - 1
    sums = [f32(0) for _ in range(4 * panels)]
    for tile in range(a.indptr[row] + part, a.indptr[row + 1], parts):
        lhs = fragment(a.values, tile * 256 + group * 16 + pair)
        key = a.indices[tile] * 16 + group
        updated = [
            product(
                lhs,
                transposed(b, key, first + i * 8, end),
                (sums[4 * i], sums[4 * i + 1], sums[4 * i + 2], sums[4 * i + 3]),
            )
            for i in range(panels)
        ]
        sums = [updated[i // 4][i % 4] for i in range(4 * panels)]
    return sums


@kernel
def spmm_mma_f16(a: Bsr[f16], b: Matrix[f16], c: Matrix[f16], parts: int, panels: int) -> None:
    combine(c, accumulate(a, b, halves, parts, panels), parts, panels)


@kernel
def spmm_mma_bf16(a: Bsr[bf16], b: Matrix[bf16], c: Matrix[bf16], parts: int, panels: int) -> None:
    combine(c, accumulate(a, b, bfloats, parts, panels), parts, panels)
