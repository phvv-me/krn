"""Kernels over the types that compute by tables, for tests/integration/test_tabled_types.py.

A kernel of narrow floats computes in the type of its operands and is generic over the 5 of them, so one kernel
serves every type. The rows of an output follow the order of the names the test module lists. The last kernels
compute in `c8`, the complex value of 2 `f4e2m1` parts in one byte.
"""

from krn import Matrix, Vector, block, items, kernel, math
from krn import types as T


@kernel
def operators[F: T.fp](a: Vector[F], b: Vector[F], out: Matrix[F], by_float32: Matrix[F], order: Matrix[T.u1]) -> None:
    """The 4 operators and the 6 comparisons of 2 vectors of narrow floats.

    Row k of `out` is `+ - * /` in the type itself, row k of `by_float32` the same operation in float32 between 2
    conversions, and row k of `order` is `< <= > >= == !=`."""
    for i in items(a.shape[0]):
        out[0, i] = a[i] + b[i]
        out[1, i] = a[i] - b[i]
        out[2, i] = a[i] * b[i]
        out[3, i] = a[i] / b[i]
        wide_a, wide_b = a[i].to(T.f32), b[i].to(T.f32)
        by_float32[0, i] = (wide_a + wide_b).to(a.dtype)
        by_float32[1, i] = (wide_a - wide_b).to(a.dtype)
        by_float32[2, i] = (wide_a * wide_b).to(a.dtype)
        by_float32[3, i] = (wide_a / wide_b).to(a.dtype)
        order[0, i] = a[i] < b[i]
        order[1, i] = a[i] <= b[i]
        order[2, i] = a[i] > b[i]
        order[3, i] = a[i] >= b[i]
        order[4, i] = a[i] == b[i]
        order[5, i] = a[i] != b[i]


@kernel
def in_type[F: T.fp](a: Vector[F], b: Vector[F], out: Matrix[F], order: Matrix[T.u1]) -> None:
    """The 4 operators and the 6 comparisons of 2 vectors, with no conversion.

    It is the form of `operators` for a type that no device converts to float32."""
    for i in items(a.shape[0]):
        out[0, i] = a[i] + b[i]
        out[1, i] = a[i] - b[i]
        out[2, i] = a[i] * b[i]
        out[3, i] = a[i] / b[i]
        order[0, i] = a[i] < b[i]
        order[1, i] = a[i] <= b[i]
        order[2, i] = a[i] > b[i]
        order[3, i] = a[i] >= b[i]
        order[4, i] = a[i] == b[i]
        order[5, i] = a[i] != b[i]


@kernel
def functions[F: T.fp](x: Vector[F], out: Matrix[F], negated: Vector[F]) -> None:
    """Row k of `out` is the k-th function of one value of each operand, and `negated` is its negation."""
    for i in items(x.shape[0]):
        out[0, i] = math.sqrt(x[i])
        out[1, i] = math.cbrt(x[i])
        out[2, i] = math.square(x[i])
        out[3, i] = math.recip(x[i])
        out[4, i] = math.rsqrt(x[i])
        out[5, i] = math.exp(x[i])
        out[6, i] = math.exp2(x[i])
        out[7, i] = math.expm1(x[i])
        out[8, i] = math.log(x[i])
        out[9, i] = math.log2(x[i])
        out[10, i] = math.log10(x[i])
        out[11, i] = math.log1p(x[i])
        out[12, i] = math.sin(x[i])
        out[13, i] = math.cos(x[i])
        out[14, i] = math.tan(x[i])
        out[15, i] = math.asin(x[i])
        out[16, i] = math.acos(x[i])
        out[17, i] = math.atan(x[i])
        out[18, i] = math.sinh(x[i])
        out[19, i] = math.cosh(x[i])
        out[20, i] = math.tanh(x[i])
        out[21, i] = math.asinh(x[i])
        out[22, i] = math.acosh(x[i])
        out[23, i] = math.atanh(x[i])
        out[24, i] = math.erf(x[i])
        out[25, i] = math.erfc(x[i])
        out[26, i] = math.expit(x[i])
        out[27, i] = math.floor(x[i])
        out[28, i] = math.ceil(x[i])
        out[29, i] = math.trunc(x[i])
        out[30, i] = math.rint(x[i])
        out[31, i] = math.abs(x[i])
        out[32, i] = math.sign(x[i])
        negated[i] = -x[i]


@kernel
def pairs[F: T.fp](a: Vector[F], b: Vector[F], out: Matrix[F]) -> None:
    """Row k of `out` is the k-th function of 2 values of the operands."""
    for i in items(a.shape[0]):
        out[0, i] = math.pow(a[i], b[i])
        out[1, i] = math.atan2(a[i], b[i])
        out[2, i] = math.hypot(a[i], b[i])
        out[3, i] = math.copysign(a[i], b[i])
        out[4, i] = math.fmax(a[i], b[i])
        out[5, i] = math.fmin(a[i], b[i])
        out[6, i] = math.fmod(a[i], b[i])


@kernel
def tiled[F: T.fp](a: Matrix[F], b: Matrix[F], total: Matrix[F], root: Matrix[F], less: Matrix[T.u1]) -> None:
    """The sum, the root and the order of 2 tiles of narrow floats, each element by its table."""
    rows, cols = block.tile(4), slice(0, 64)
    total[rows, cols] = a[rows, cols] + b[rows, cols]
    root[rows, cols] = math.sqrt(a[rows, cols])
    less[rows, cols] = a[rows, cols] < b[rows, cols]


@kernel
def unpacked(a: Vector[T.f4e2m1x2], b: Vector[T.f4e2m1x2], total: Vector[T.f4e2m1], root: Vector[T.f4e2m1]) -> None:
    """The sum and the root of the elements of vectors packed 2 codes to a byte, which load as `f4e2m1`."""
    for i in items(a.shape[0]):
        first, second = a[i].to(T.f4e2m1), b[i].to(T.f4e2m1)  # the type of a loaded element, said for the checkers
        total[i] = first + second
        root[i] = math.sqrt(first)


@kernel
def fused3[F: T.fp](a: Vector[F], b: Vector[F], c: Vector[F], out: Vector[F]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fma(a[i], b[i], c[i])


@kernel
def limited[F: T.fp](x: Vector[F], low: Vector[F], high: Vector[F], out: Matrix[F]) -> None:
    """Row 0 of `out` is x limited to [low, high], and row 1 is x with `high` in place of each value below `low`."""
    for i in items(x.shape[0]):
        out[0, i] = math.clip(x[i], low[i], high[i])
        out[1, i] = math.replace_lt(x[i], low[i], high[i])


@kernel
def scales(
    a: Vector[T.e8m0],
    b: Vector[T.e8m0],
    product: Vector[T.e8m0],
    quotient: Vector[T.e8m0],
    total: Vector[T.e8m0],
    difference: Vector[T.e8m0],
    less: Vector[T.u1],
) -> None:
    """The arithmetic and the order of 2 vectors of block scales, each a power of two."""
    for i in items(a.shape[0]):
        product[i] = a[i] * b[i]
        quotient[i] = a[i] / b[i]
        total[i] = a[i] + b[i]
        difference[i] = a[i] - b[i]
        less[i] = a[i] < b[i]


@kernel
def unlisted(x: Vector[T.f8e4m3fn], out: Vector[T.f8e4m3fn]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.j0(x[i])


@kernel
def unlisted_of_any[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    """A function with no table for any float of 8 bits, of each element."""
    for i in items(x.shape[0]):
        out[i] = math.j0(x[i])


@kernel
def fused(x: Vector[T.f8e4m3fn], out: Vector[T.f8e4m3fn]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.fma(x[i], x[i], x[i])


@kernel
def computed_in_a_byte(
    a: Vector[T.c8],
    b: Vector[T.c8],
    out: Vector[T.c8],
    turned: Vector[T.c8],
    size: Vector[T.f4e2m1],
    same: Vector[T.u1],
) -> None:
    """The arithmetic of every pair of `c8` values.

    `out` holds 4 runs of n values: the sum, the difference, the product and the quotient. `turned` holds 2 runs:
    the negation and the conjugate of a. `size` is the absolute value of a, and `same` says whether the pair is
    equal."""
    count = a.shape[0]
    for i in items(count):
        out[i] = a[i] + b[i]
        out[count + i] = a[i] - b[i]
        out[2 * count + i] = a[i] * b[i]
        out[3 * count + i] = a[i] / b[i]
        turned[i] = -a[i]
        turned[count + i] = math.conj(a[i])
        size[i] = math.abs(a[i])
        same[i] = a[i] == b[i]


@kernel
def five_of_a_complex[C: T.cfp](z: Vector[C], out: Matrix[C]) -> None:
    """exp, log, sqrt, sin and tanh of each complex value of narrow parts, a row a function."""
    for i in items(z.shape[0]):
        out[0, i] = math.exp(z[i])
        out[1, i] = math.log(z[i])
        out[2, i] = math.sqrt(z[i])
        out[3, i] = math.sin(z[i])
        out[4, i] = math.tanh(z[i])


@kernel
def root_in_a_byte(z: Vector[T.c8], out: Vector[T.c8]) -> None:
    for i in items(z.shape[0]):
        out[i] = math.sqrt(z[i])


@kernel
def unlisted_in_a_byte(z: Vector[T.c8], out: Vector[T.c8], twin: Vector[T.c8]) -> None:
    """A function with no table for the type, and the same function computed in `c64` by written conversions."""
    for i in items(z.shape[0]):
        out[i] = math.atan(z[i])
        twin[i] = math.atan(z[i].to(T.c64)).to(T.c8)


@kernel
def formless_in_a_byte(z: Vector[T.c8], out: Vector[T.c8]) -> None:
    for i in items(z.shape[0]):
        out[i] = math.erf(z[i])


@kernel
def computed_in_2_bytes(
    a: Vector[T.c16],
    b: Vector[T.c16],
    out: Vector[T.c16],
    turned: Vector[T.c16],
    size: Vector[T.f8e4m3fn],
    same: Vector[T.u1],
) -> None:
    """The arithmetic of pairs of `c16` values, laid out as `computed_in_a_byte` lays out that of `c8`."""
    count = a.shape[0]
    for i in items(count):
        out[i] = a[i] + b[i]
        out[count + i] = a[i] - b[i]
        out[2 * count + i] = a[i] * b[i]
        out[3 * count + i] = a[i] / b[i]
        turned[i] = -a[i]
        turned[count + i] = math.conj(a[i])
        size[i] = math.abs(a[i])
        same[i] = a[i] == b[i]


@kernel
def root_in_2_bytes(z: Vector[T.c16], out: Vector[T.c16]) -> None:
    for i in items(z.shape[0]):
        out[i] = math.sqrt(z[i])


@kernel
def unlisted_in_2_bytes(z: Vector[T.c16], out: Vector[T.c16], twin: Vector[T.c16]) -> None:
    """A function with no table for the type, and the same function computed in `c64` by written conversions."""
    for i in items(z.shape[0]):
        out[i] = math.atan(z[i])
        twin[i] = math.atan(z[i].to(T.c64)).to(T.c16)


@kernel
def formless_in_2_bytes(z: Vector[T.c16], out: Vector[T.c16]) -> None:
    for i in items(z.shape[0]):
        out[i] = math.erf(z[i])
