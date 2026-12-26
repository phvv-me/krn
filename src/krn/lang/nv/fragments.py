"""Register words and FP32 accumulation for 16 by 8 by 16 warp products."""

from ... import Kernel, Matrix, Vector, kernel, math
from ...la.sparse.rows import PackedRows
from ...types import f32, fp, i64, u16, u32, u64, uint
from .instructions import (
    mma_sync_m16n8k16_bf16,
    mma_sync_m16n8k16_f16,
    mma_sync_m16n8k32_mxf8,
    mma_sync_m16n8k64_mxf4,
    mma_sync_m16n8k64_mxf4nvf4,
)


@kernel
def word[F: fp](low: F, high: F) -> u32:
    return u32(math.bitcast(low, u16)) | (u32(math.bitcast(high, u16)) << 16)


@kernel
def word64(low: f32, high: f32) -> u64:
    return u64(math.bitcast(low, u32)) | (u64(math.bitcast(high, u32)) << 32)


@kernel
def bfloats(
    a: tuple[u32, u32, u32, u32], b: tuple[u32, u32], c: tuple[f32, f32, f32, f32]
) -> tuple[f32, f32, f32, f32]:
    return mma_sync_m16n8k16_bf16(a, b, c)


@kernel
def halves(a: tuple[u32, u32, u32, u32], b: tuple[u32, u32], c: tuple[f32, f32, f32, f32]) -> tuple[f32, f32, f32, f32]:
    return mma_sync_m16n8k16_f16(a, b, c)


@kernel
def panel_pair[F: fp](values: Matrix[F], row: i64, k: i64) -> u32:
    return word(values[row, k], values[row, k + 1])


@kernel
def transposed_tile[F: fp](
    values: Matrix[F] | PackedRows[F] | tuple[Vector[F], int, int, int],
    i: i64,
    j: i64,
    lane: i64,
    k: i64,
    other: i64,
    sums: list[f32],
    product: Kernel[..., tuple[f32, f32, f32, f32]],
    pair: Kernel[..., u32],
) -> list[f32]:
    """Multiply one 16 by 16 panel by a transposed panel in two warp instructions."""
    g, offset = lane // 4, k + (lane % 4) * 2
    a = (
        pair(values, i + g, offset),
        pair(values, i + g + 8, offset),
        pair(values, i + g, offset + 8),
        pair(values, i + g + 8, offset + 8),
    )
    offset = other + (lane % 4) * 2
    b = (pair(values, j + g, offset), pair(values, j + g, offset + 8))
    c = (pair(values, j + g + 8, offset), pair(values, j + g + 8, offset + 8))
    first = product(a, b, (sums[0], sums[1], sums[2], sums[3]))
    second = product(a, c, (sums[4], sums[5], sums[6], sums[7]))
    return [*first, *second]


@kernel
def _scaled_fragment[S: uint](
    codes: Matrix[u32],
    scales: Vector[S],
    lhs: tuple[u32, u32, u32, u32],
    sa: u32,
    row: i64,
    k: i64,
    sums: list[f32],
    index: int,
) -> tuple[f32, f32, f32, f32]:
    rhs = (codes[row, k], codes[row, k + 4])
    prev = (sums[index], sums[index + 1], sums[index + 2], sums[index + 3])
    if scales.dtype.bits == 8:
        a, b, c, d = mma_sync_m16n8k32_mxf8(lhs, rhs, prev, sa, u32(scales[row]))
    elif scales.dtype.bits == 16:
        a, b, c, d = mma_sync_m16n8k64_mxf4(lhs, rhs, prev, sa, u32(scales[row]))
    else:
        a, b, c, d = mma_sync_m16n8k64_mxf4nvf4(lhs, rhs, prev, sa, u32(scales[row]))
    return a, b, c, d


@kernel
def scaled_panel[S: uint](
    codes: Matrix[u32],
    scales: Vector[S],
    other: Matrix[u32],
    factors: Vector[S],
    i: i64,
    j: i64,
    k: i64,
    stride: i64,
    sums: list[f32],
    start: int,
) -> list[f32]:
    """Accumulate one 16 by 32 output from block-scaled panels in registers."""
    offset = 8 * stride
    sa = u32(scales[i + offset * (k % 2)])
    lhs = (codes[i, k], codes[i + offset, k], codes[i, k + 4], codes[i + offset, k + 4])
    a = _scaled_fragment(other, factors, lhs, sa, j, k, sums, start)
    b = _scaled_fragment(other, factors, lhs, sa, j + offset, k, sums, start + 4)
    c = _scaled_fragment(other, factors, lhs, sa, j + 2 * offset, k, sums, start + 8)
    d = _scaled_fragment(other, factors, lhs, sa, j + 3 * offset, k, sums, start + 12)
    return [*a, *b, *c, *d]
