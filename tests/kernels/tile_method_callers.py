from krn import Matrix, block, kernel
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
