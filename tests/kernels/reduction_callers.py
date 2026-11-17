"""The reductions of a tile, each a kernel of one call so that a failure names its reduction. A 5 by 250 matrix makes
the block of four rows and the 250 lanes both ragged; the accumulator and the result are named by keyword where a
kernel tests them. A reduction keeps its rank, so each kernel adds it to a zero of the store's shape before storing."""

from krn import Matrix, block, kernel, zeros
from krn import types as T


@kernel
def row_sum(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f32, 4, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_prod(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f32, 4, 1)
    total += x[rows, cols].prod(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_mean(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f32, 4, 1)
    total += x[rows, cols].mean(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_norm(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f32, 4, 1)
    total += x[rows, cols].norm(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_logsumexp(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f32, 4, 1)
    total += x[rows, cols].logsumexp(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_max(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f32, 4, 1)
    total += x[rows, cols].max(keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_min(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f32, 4, 1)
    total += x[rows, cols].min(keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_half(x: Matrix[T.f16], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f16, 4, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_half_accumulated(x: Matrix[T.f16], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f16, 4, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.f32)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_half_wide(x: Matrix[T.f16], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f32, 4, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, D=T.f32)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_half_named(x: Matrix[T.f16], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f16, 4, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.f16)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_unsigned(x: Matrix[T.u32], out: Matrix[T.u32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.u32, 4, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_narrow(x: Matrix[T.u32], out: Matrix[T.u32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.u32, 4, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.u8)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_float_integer(x: Matrix[T.f32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.i32, 4, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.i32)
    out[rows, slice(0, 1)] = total


@kernel
def row_max_unsigned(x: Matrix[T.u32], out: Matrix[T.u32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.u32, 4, 1)
    total += x[rows, cols].max(keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_wide(x: Matrix[T.f32], out: Matrix[T.f64]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.f64, 4, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.f64, D=T.f64)
    out[rows, slice(0, 1)] = total


@kernel
def block_sum(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 128)
    in_rows, in_cols = block.tile(8, 256)
    out[rows, cols] = x[in_rows, in_cols].sum[2, 2]()


@kernel
def block_mean(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 128)
    in_rows, in_cols = block.tile(8, 256)
    out[rows, cols] = x[in_rows, in_cols].mean[2, 2]()


@kernel
def block_max(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 128)
    in_rows, in_cols = block.tile(8, 256)
    out[rows, cols] = x[in_rows, in_cols].max[2, 2]()


@kernel
def block_min(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 128)
    in_rows, in_cols = block.tile(8, 256)
    out[rows, cols] = x[in_rows, in_cols].min[2, 2]()


@kernel
def row_argmax(x: Matrix[T.f32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.i32, 4, 1)
    total += x[rows, cols].argmax(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_argmin(x: Matrix[T.f32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.i32, 4, 1)
    total += x[rows, cols].argmin(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_argmax_i32(x: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    total = zeros(T.i32, 4, 1)
    total += x[rows, cols].argmax(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total
