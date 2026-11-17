"""The elementwise methods that delegate to `krn.math` (activations, round, abs, clip, where, replace_*), each a kernel
of one call on a tile of a ragged 5 by 250 matrix, or its in-place form on the whole tensor, so that a failure names
its method. Also the integer and half-precision forms, and `where` with a literal first."""

from krn import Matrix, block, kernel
from krn import types as T
from krn.math import where


@kernel
def tile_relu(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].relu()


@kernel
def tile_gelu(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].gelu()


@kernel
def tile_silu(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].silu()


@kernel
def tile_sigmoid(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].sigmoid()


@kernel
def tile_softplus(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].softplus()


@kernel
def tile_round(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].round()


@kernel
def tile_round_away(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].round_away()


@kernel
def tile_abs(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].abs()


@kernel
def tile_clip(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].clip(-1.0, 1.5)


@kernel
def tile_where(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].where(x[rows, cols] > 0.0, 2.0)


@kernel
def tile_where_callable(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].where(lambda v: v < -1.0, 2.0)


@kernel
def where_literal_first(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = where(x[rows, cols] > 0.0, 2.0, x[rows, cols])


@kernel
def where_of_two_integers(x: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(8, 8)
    sign = where(x[rows, cols] < 0, -1, 1)
    out[rows, cols] = sign * x[rows, cols]


@kernel
def tile_replace_lt(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].replace_lt(0.5, 7.0)


@kernel
def tile_replace_le(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].replace_le(0.5, 7.0)


@kernel
def tile_replace_gt(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].replace_gt(0.5, 7.0)


@kernel
def tile_replace_ge(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].replace_ge(0.5, 7.0)


@kernel
def tile_replace_eq(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].replace_eq(0.5, 7.0)


@kernel
def tile_replace_ne(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].replace_ne(0.5, 7.0)


@kernel
def tile_replace_nan(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].replace_nan(7.0)


@kernel
def tensor_relu(x: Matrix[T.f32]) -> None:
    x.relu_()


@kernel
def tensor_gelu(x: Matrix[T.f32]) -> None:
    x.gelu_()


@kernel
def tensor_silu(x: Matrix[T.f32]) -> None:
    x.silu_()


@kernel
def tensor_sigmoid(x: Matrix[T.f32]) -> None:
    x.sigmoid_()


@kernel
def tensor_softplus(x: Matrix[T.f32]) -> None:
    x.softplus_()


@kernel
def tensor_round(x: Matrix[T.f32]) -> None:
    x.round_()


@kernel
def tensor_round_away(x: Matrix[T.f32]) -> None:
    x.round_away_()


@kernel
def tensor_abs(x: Matrix[T.f32]) -> None:
    x.abs_()


@kernel
def tensor_clip(x: Matrix[T.f32]) -> None:
    x.clip_(-1.0, 1.5)


@kernel
def tensor_where(x: Matrix[T.f32]) -> None:
    x.where_(lambda v: v > 0.0, 2.0)


@kernel
def tensor_replace_lt(x: Matrix[T.f32]) -> None:
    x.replace_lt_(0.5, 7.0)


@kernel
def tensor_replace_le(x: Matrix[T.f32]) -> None:
    x.replace_le_(0.5, 7.0)


@kernel
def tensor_replace_gt(x: Matrix[T.f32]) -> None:
    x.replace_gt_(0.5, 7.0)


@kernel
def tensor_replace_ge(x: Matrix[T.f32]) -> None:
    x.replace_ge_(0.5, 7.0)


@kernel
def tensor_replace_eq(x: Matrix[T.f32]) -> None:
    x.replace_eq_(0.5, 7.0)


@kernel
def tensor_replace_ne(x: Matrix[T.f32]) -> None:
    x.replace_ne_(0.5, 7.0)


@kernel
def tensor_replace_nan(x: Matrix[T.f32]) -> None:
    x.replace_nan_(7.0)


@kernel
def half_gelu(x: Matrix[T.f16], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].gelu()


@kernel
def half_sigmoid(x: Matrix[T.f16], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].sigmoid()


@kernel
def half_silu(x: Matrix[T.f16], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].silu()


@kernel
def half_softplus(x: Matrix[T.f16], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].softplus()


@kernel
def half_relu(x: Matrix[T.f16], out: Matrix[T.f16]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].relu()


@kernel
def int_abs(x: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].abs()


@kernel
def int_clip(x: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].clip(-3, 4)


@kernel
def int_replace_lt(x: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].replace_lt(0, 7)


@kernel
def where_checked_quotient(n: Matrix[T.i32], d: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = where(d[rows, cols] != 0, n[rows, cols] // d[rows, cols], 0)


@kernel
def where_both_checked_quotients(n: Matrix[T.i32], d: Matrix[T.i32], e: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = where(d[rows, cols] != 0, n[rows, cols] // d[rows, cols], n[rows, cols] // e[rows, cols])
