from krn import Matrix, Vector, items, kernel, math
from krn import types as T


@kernel
def elementary[F: T.fp](x: Vector[F], out: Matrix[F]) -> None:
    """8 elementary functions of one half, which a device with no half form of them reads from tables."""
    for i in items(x):
        out[0, i] = math.exp(x[i])
        out[1, i] = math.log(x[i])
        out[2, i] = math.sin(x[i])
        out[3, i] = math.tanh(x[i])
        out[4, i] = math.atanh(x[i])
        out[5, i] = math.cbrt(x[i])
        out[6, i] = math.erf(x[i])
        out[7, i] = math.rsqrt(x[i])


@kernel
def over_constants[F: T.fp](x: Vector[F], out: Matrix[F]) -> None:
    """`x` over constants whose reciprocals round in each way, the first two of them through f32 as well."""
    for i in items(x):
        out[0, i] = x[i] / 1.5
        out[1, i] = x[i] / 14.0
        out[2, i] = x[i] / -0.1
        out[3, i] = x[i] / 4.0
        out[4, i] = x[i] / 60000.0
        out[5, i] = x[i] / 5.960464477539063e-08
        out[6, i] = x[i].to(T.f32) / 1.5
        out[7, i] = x[i].to(T.f32) / 14.0


@kernel
def lengths[F: T.fp](a: Vector[F], b: Vector[F], out: Vector[F]) -> None:
    """The length sqrt(a * a + b * b) of each pair of halves."""
    for i in items(a):
        out[i] = math.hypot(a[i], b[i])
