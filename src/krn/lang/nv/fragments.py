"""Register words and FP32 accumulation for 16 by 8 by 16 warp products."""

from collections.abc import Mapping

from ... import Kernel, Matrix, Vector, kernel, math
from ...la.sparse.rows import PackedRows
from ...types import Scalar, bf16, f16, f32, fp, i64, u16, u32
from .instructions import (
    mma_sync_m16n8k16_bf16,
    mma_sync_m16n8k16_f16,
)


@kernel
def word[F: fp](low: F, high: F) -> u32:
    return u32(math.bitcast(low, u16)) | (u32(math.bitcast(high, u16)) << 16)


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


type Fused = Kernel[..., tuple[f32, f32, f32, f32]]
MMA: Mapping[type[Scalar], Fused] = {bf16: bfloats, f16: halves}
"""The product of a fragment on the matrix unit, for each type it takes."""
