"""Every converted `@Unary` operation of `krn.math` on a float scalar in a loop and on a Tile of a ragged 5 by 250
matrix, one kernel per call so a failure names it. The binary forms `fmod` and `nextafter` take two same-shaped
operands."""

from krn import Matrix, Vector, block, items, kernel, math
from krn import types as T


@kernel
def scalar_exp(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp(x[i])


@kernel
def tile_exp(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.exp(x[rows, cols])


@kernel
def scalar_exp2(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp2(x[i])


@kernel
def tile_exp2(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.exp2(x[rows, cols])


@kernel
def scalar_exp10(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp10(x[i])


@kernel
def tile_exp10(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.exp10(x[rows, cols])


@kernel
def scalar_expm1(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.expm1(x[i])


@kernel
def tile_expm1(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.expm1(x[rows, cols])


@kernel
def scalar_log(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log(x[i])


@kernel
def tile_log(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.log(x[rows, cols])


@kernel
def scalar_log2(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log2(x[i])


@kernel
def tile_log2(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.log2(x[rows, cols])


@kernel
def scalar_log10(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log10(x[i])


@kernel
def tile_log10(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.log10(x[rows, cols])


@kernel
def scalar_log1p(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.log1p(x[i])


@kernel
def tile_log1p(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.log1p(x[rows, cols])


@kernel
def scalar_sqrt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])


@kernel
def tile_sqrt(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.sqrt(x[rows, cols])


@kernel
def scalar_recip(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.recip(x[i])


@kernel
def tile_recip(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.recip(x[rows, cols])


@kernel
def scalar_rsqrt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.rsqrt(x[i])


@kernel
def tile_rsqrt(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.rsqrt(x[rows, cols])


@kernel
def scalar_cbrt(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cbrt(x[i])


@kernel
def tile_cbrt(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.cbrt(x[rows, cols])


@kernel
def scalar_erf(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.erf(x[i])


@kernel
def tile_erf(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.erf(x[rows, cols])


@kernel
def scalar_sin(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sin(x[i])


@kernel
def tile_sin(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.sin(x[rows, cols])


@kernel
def scalar_cos(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cos(x[i])


@kernel
def tile_cos(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.cos(x[rows, cols])


@kernel
def scalar_asin(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.asin(x[i])


@kernel
def tile_asin(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.asin(x[rows, cols])


@kernel
def scalar_acos(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.acos(x[i])


@kernel
def tile_acos(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.acos(x[rows, cols])


@kernel
def scalar_atan(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.atan(x[i])


@kernel
def tile_atan(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.atan(x[rows, cols])


@kernel
def scalar_sinpi(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sinpi(x[i])


@kernel
def tile_sinpi(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.sinpi(x[rows, cols])


@kernel
def scalar_cospi(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cospi(x[i])


@kernel
def tile_cospi(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.cospi(x[rows, cols])


@kernel
def scalar_tanpi(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tanpi(x[i])


@kernel
def tile_tanpi(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.tanpi(x[rows, cols])


@kernel
def scalar_tanh(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.tanh(x[i], method="precise")


@kernel
def tile_tanh(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.tanh(x[rows, cols], method="precise")


@kernel
def scalar_sinh(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sinh(x[i])


@kernel
def tile_sinh(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.sinh(x[rows, cols])


@kernel
def scalar_cosh(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.cosh(x[i])


@kernel
def tile_cosh(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.cosh(x[rows, cols])


@kernel
def scalar_asinh(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.asinh(x[i])


@kernel
def tile_asinh(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.asinh(x[rows, cols])


@kernel
def scalar_acosh(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.acosh(x[i])


@kernel
def tile_acosh(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.acosh(x[rows, cols])


@kernel
def scalar_atanh(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.atanh(x[i])


@kernel
def tile_atanh(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.atanh(x[rows, cols])


@kernel
def scalar_floor(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.floor(x[i])


@kernel
def tile_floor(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.floor(x[rows, cols])


@kernel
def scalar_ceil(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.ceil(x[i])


@kernel
def tile_ceil(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.ceil(x[rows, cols])


@kernel
def scalar_trunc(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.trunc(x[i])


@kernel
def tile_trunc(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.trunc(x[rows, cols])


@kernel
def scalar_round_away(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.round_away(x[i])


@kernel
def tile_round_away(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.round_away(x[rows, cols])


@kernel
def scalar_relu(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.relu(x[i])


@kernel
def tile_relu(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.relu(x[rows, cols])


@kernel
def scalar_gelu(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.gelu(x[i])


@kernel
def tile_gelu(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.gelu(x[rows, cols])


@kernel
def scalar_silu(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.silu(x[i])


@kernel
def tile_silu(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.silu(x[rows, cols])


@kernel
def scalar_softplus(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.softplus(x[i])


@kernel
def tile_softplus(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.softplus(x[rows, cols])


@kernel
def scalar_fmod(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.fmod(x[i], y[i])


@kernel
def tile_fmod(x: Matrix[T.f32], y: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.fmod(x[rows, cols], y[rows, cols])


@kernel
def scalar_nextafter(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.nextafter(x[i], y[i])


@kernel
def tile_nextafter(x: Matrix[T.f32], y: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 250)
    out[rows, cols] = math.nextafter(x[rows, cols], y[rows, cols])
