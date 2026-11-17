"""Methods that delegate to `krn.math`, called on a tile and on a whole tensor in place, each a kernel of one call so
that a failure names its method. Also the `**` operator on a scalar, and a scalar method that is refused. The matrices
are 5 by 250, so the block of four rows and the 250 columns are both ragged."""

from krn import Matrix, block, items, kernel
from krn import types as T


@kernel
def tile_exp(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].exp()


@kernel
def tile_exp2(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].exp2()


@kernel
def tile_exp10(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].exp10()


@kernel
def tile_expm1(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].expm1()


@kernel
def tile_log(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].log()


@kernel
def tile_log2(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].log2()


@kernel
def tile_log10(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].log10()


@kernel
def tile_log1p(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].log1p()


@kernel
def tile_sqrt(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].sqrt()


@kernel
def tile_rsqrt(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].rsqrt()


@kernel
def tile_recip(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].recip()


@kernel
def tile_cbrt(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].cbrt()


@kernel
def tile_erf(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].erf()


@kernel
def tile_sin(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].sin()


@kernel
def tile_cos(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].cos()


@kernel
def tile_tanh(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].tanh()


@kernel
def tile_floor(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].floor()


@kernel
def tile_ceil(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].ceil()


@kernel
def tile_trunc(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].trunc()


@kernel
def tile_pow(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].pow(2.5)


@kernel
def tile_fma(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].fma(2.0, 0.5)


@kernel
def tile_power_operator(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols] ** 2.5


@kernel
def tile_chain(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = x[rows, cols].exp().sqrt().log()


@kernel
def tensor_exp(x: Matrix[T.f32]) -> None:
    x.exp_()


@kernel
def tensor_exp2(x: Matrix[T.f32]) -> None:
    x.exp2_()


@kernel
def tensor_exp10(x: Matrix[T.f32]) -> None:
    x.exp10_()


@kernel
def tensor_expm1(x: Matrix[T.f32]) -> None:
    x.expm1_()


@kernel
def tensor_log(x: Matrix[T.f32]) -> None:
    x.log_()


@kernel
def tensor_log2(x: Matrix[T.f32]) -> None:
    x.log2_()


@kernel
def tensor_log10(x: Matrix[T.f32]) -> None:
    x.log10_()


@kernel
def tensor_log1p(x: Matrix[T.f32]) -> None:
    x.log1p_()


@kernel
def tensor_sqrt(x: Matrix[T.f32]) -> None:
    x.sqrt_()


@kernel
def tensor_rsqrt(x: Matrix[T.f32]) -> None:
    x.rsqrt_()


@kernel
def tensor_recip(x: Matrix[T.f32]) -> None:
    x.recip_()


@kernel
def tensor_cbrt(x: Matrix[T.f32]) -> None:
    x.cbrt_()


@kernel
def tensor_erf(x: Matrix[T.f32]) -> None:
    x.erf_()


@kernel
def tensor_sin(x: Matrix[T.f32]) -> None:
    x.sin_()


@kernel
def tensor_cos(x: Matrix[T.f32]) -> None:
    x.cos_()


@kernel
def tensor_tanh(x: Matrix[T.f32]) -> None:
    x.tanh_()


@kernel
def tensor_floor(x: Matrix[T.f32]) -> None:
    x.floor_()


@kernel
def tensor_ceil(x: Matrix[T.f32]) -> None:
    x.ceil_()


@kernel
def tensor_trunc(x: Matrix[T.f32]) -> None:
    x.trunc_()


@kernel
def tensor_pow(x: Matrix[T.f32]) -> None:
    x.pow_(2.5)


@kernel
def tensor_fma(x: Matrix[T.f32]) -> None:
    x.fma_(2.0, 0.5)


@kernel
def scalar_exp_method(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for r in items(x.shape[0]):
        for c in range(x.shape[1]):
            out[r, c] = x[r, c].exp()


@kernel
def scalar_power_operator(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for r in items(x.shape[0]):
        for c in range(x.shape[1]):
            out[r, c] = x[r, c] ** 2.5


@kernel
def tile_and_softmax(x: Matrix[T.f32], out: Matrix[T.u1]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    out[rows, cols] = (x[rows, cols] > -1.0) and (x[rows, cols].softmax[1, 8]() > 0.05)


@kernel
def tile_or_softmax(x: Matrix[T.f32], out: Matrix[T.u1]) -> None:
    rows, cols = block.tile(4), slice(0, 256)
    out[rows, cols] = (x[rows, cols] < -1.0) or (x[rows, cols].softmax[1, 8]() > 0.05)
