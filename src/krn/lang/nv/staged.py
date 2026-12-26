"""Warp products of stored 16-row half-precision blocks staged through shared memory."""

from ... import Kernel, Matrix, Vector, block, kernel, shared_array, static_assert
from ...la.sparse.rows import Bsr
from ...types import bf16, f16, f32, fp, u32, u64
from ..staging import stage_columns
from .fragments import bfloats, halves, word
from .instructions import cp_async, cp_async_commit_group, cp_async_wait_all, ldmatrix_x4


@kernel
def stage_rows[F: fp](b: Matrix[F], right: Vector[F], first: u32, shape: tuple[int, int]) -> None:
    """Issue the 16-byte copies of the 16 rows of B from row `first` on.

    `shape` is `panels`, the lanes that copy a row, and `pad`, the elements a staged row is longer by. Every copy
    reads whole row segments. Two lanes a row asked the cache for each line `panels / 2` times over, which took 1.6
    times as long (RTX 5080, 2026-12-18)."""
    panels, pad = shape
    lane = block.thread_rank()
    vector = lane % panels
    column = block.index().y * (panels * 8) + vector * 8
    stride = 8 * panels + pad
    key = first + lane // panels
    target = lane // panels * stride + vector * 8
    if column < b.shape[1]:
        for i in range(panels // 2):
            cp_async(right[target + i * (32 // panels) * stride], b[key + i * (32 // panels), column], 16)
    else:
        for i in range(panels // 2):
            cp_async(right[target + i * (32 // panels) * stride], b[key + i * (32 // panels), 0], 16, 0)


@kernel
def staged_product[F: fp](
    buffers: tuple[Vector[F], Vector[F]],
    sums: list[f32],
    product: Kernel[..., tuple[f32, f32, f32, f32]],
    shape: tuple[int, int],
) -> list[f32]:
    """Add the product of the staged tile to a warp's `panels` fragments."""
    left, right = buffers
    panels, pad = shape
    lane = block.thread_rank()
    k, half = lane % 16, lane // 16
    stride = 8 * panels + pad
    lhs = ldmatrix_x4(left[k * 16 + 8 * half])
    words = [ldmatrix_x4(right[k * stride + (2 * i + half) * 8], trans=True) for i in range(panels // 2)]
    updated = [
        product(
            lhs,
            (words[i // 2][2 * (i % 2)], words[i // 2][2 * (i % 2) + 1]),
            (sums[4 * i], sums[4 * i + 1], sums[4 * i + 2], sums[4 * i + 3]),
        )
        for i in range(panels)
    ]
    return [updated[i // 4][i % 4] for i in range(4 * panels)]


@kernel
def staged[F: fp](
    a: Bsr[F], b: Matrix[F], product: Kernel[..., tuple[f32, f32, f32, f32]], panels: int, pad: int
) -> list[f32]:
    """One warp a block copies each stored tile and its rows of B into shared memory, then multiplies.

    `pad` is 16 elements where a row of B is a whole number of 32-byte sectors and 8 where every other row starts half
    a sector in. A staged row then starts where its source does within a sector, and the 16 rows one matrix load reads
    spread evenly over the banks. Rows packed without it took 126 us for 10,000 features, and rows half a sector off
    their sources 176, against 107 (RTX 5080, 2026-12-19). No barrier stands between a wait and a matrix load: a warp
    waits on its own copies and reads them in step."""
    static_assert(panels in (4, 8, 16), "whole row segments of 16-byte copies fill a warp")
    static_assert(pad in (8, 16), "a staged row keeps its source's place in a sector")
    lane, row = block.thread_rank(), block.index().x
    left = shared_array(a.values.dtype, 256)
    right = shared_array(b.dtype, 16 * (8 * panels + pad))
    sums = [f32(0) for _ in range(4 * panels)]
    for tile in range(a.indptr[row], a.indptr[row + 1]):
        cp_async(left[8 * lane], a.values[tile * 256 + 8 * lane], 16)
        stage_rows(b, right, a.indices[tile] * 16, (panels, pad))
        cp_async_commit_group()
        cp_async_wait_all()
        sums = staged_product((left, right), sums, product, (panels, pad))
    return sums


@kernel
def store_rows[F: fp](b: Matrix[F], words: Vector[u64], sums: list[f32], panels: int) -> None:
    """Round a warp's fragments into shared words, then store whole row segments, 8 bytes a lane.

    `words` is the 64-bit view of the result, and `b` gives the result's type and width."""
    lane = block.thread_rank()
    row = block.index().x * 16
    width = b.shape[1]
    rounded = shared_array(u32, 64 * panels)
    stage_columns(rounded, [word(sums[2 * k].to(b.dtype), sums[2 * k + 1].to(b.dtype)) for k in range(2 * panels)])
    block.sync()
    piece = lane % (2 * panels)
    column = block.index().y * (panels * 8) + 4 * piece
    for j in range(panels):
        line = u32(j * (16 // panels)) + lane // (2 * panels)
        if column < width:
            base = line % 8 * 4 + piece % 2 * 2 + (piece // 2 * 2 + line // 8) * 32
            words[(row + line) * (width // 4) + column // 4] = u64(rounded[base]) | (u64(rounded[base + 1]) << 32)


@kernel
def spmm_staged_f16(a: Bsr[f16], b: Matrix[f16], words: Vector[u64], panels: int, pad: int) -> None:
    store_rows(b, words, staged(a, b, halves, panels, pad), panels)


@kernel
def spmm_staged_bf16(a: Bsr[bf16], b: Matrix[bf16], words: Vector[u64], panels: int, pad: int) -> None:
    store_rows(b, words, staged(a, b, bfloats, panels, pad), panels)
