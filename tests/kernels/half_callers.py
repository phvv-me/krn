"""Kernels over the half precision types, for tests/integration/test_half_forms.py.

Each kernel is generic over `f16` and `bf16` and writes one function a row, in the order of the names the test module
lists beside it.
"""

from krn import Matrix, Vector, items, kernel, math
from krn import types as T


@kernel
def tabled[F: T.fp](x: Vector[F], out: Matrix[F]) -> None:
    """The functions of one half that no device has an instruction for: the activations, and the modes of the root
    and of the reciprocal."""
    for i in items(x.shape[0]):
        out[0, i] = math.gelu(x[i])
        out[1, i] = math.sigmoid(x[i])
        out[2, i] = math.silu(x[i])
        out[3, i] = math.softplus(x[i])
        out[4, i] = math.sqrt(x[i], T.rd)
        out[5, i] = math.sqrt(x[i], T.ru)
        out[6, i] = math.sqrt(x[i], T.rz)
        out[7, i] = math.recip(x[i], T.rd)
        out[8, i] = math.recip(x[i], T.ru)
        out[9, i] = math.recip(x[i], T.rz)


@kernel
def elementary[F: T.fp](x: Vector[F], out: Matrix[F]) -> None:
    """8 elementary functions of one half, which a device with no half form of them reads from tables."""
    for i in items(x.shape[0]):
        out[0, i] = math.exp(x[i])
        out[1, i] = math.log(x[i])
        out[2, i] = math.sin(x[i])
        out[3, i] = math.tanh(x[i])
        out[4, i] = math.atanh(x[i])
        out[5, i] = math.cbrt(x[i])
        out[6, i] = math.erf(x[i])
        out[7, i] = math.rsqrt(x[i])


@kernel
def directed[F: T.fp](a: Vector[F], b: Vector[F], out: Matrix[F]) -> None:
    """The sum, the difference, the product and the quotient of 2 halves, each toward minus infinity, plus infinity
    and zero."""
    for i in items(a.shape[0]):
        out[0, i] = math.add(a[i], b[i], T.rd)
        out[1, i] = math.add(a[i], b[i], T.ru)
        out[2, i] = math.add(a[i], b[i], T.rz)
        out[3, i] = math.sub(a[i], b[i], T.rd)
        out[4, i] = math.sub(a[i], b[i], T.ru)
        out[5, i] = math.sub(a[i], b[i], T.rz)
        out[6, i] = math.mul(a[i], b[i], T.rd)
        out[7, i] = math.mul(a[i], b[i], T.ru)
        out[8, i] = math.mul(a[i], b[i], T.rz)
        out[9, i] = math.div(a[i], b[i], T.rd)
        out[10, i] = math.div(a[i], b[i], T.ru)
        out[11, i] = math.div(a[i], b[i], T.rz)


@kernel
def fused[F: T.fp](a: Vector[F], b: Vector[F], c: Vector[F], out: Matrix[F]) -> None:
    """a * b + c of 3 halves with one rounding: to nearest, then toward minus infinity, plus infinity and zero."""
    for i in items(a.shape[0]):
        out[0, i] = math.fma(a[i], b[i], c[i])
        out[1, i] = math.fma(a[i], b[i], c[i], T.rd)
        out[2, i] = math.fma(a[i], b[i], c[i], T.ru)
        out[3, i] = math.fma(a[i], b[i], c[i], T.rz)


@kernel
def lengths[F: T.fp](a: Vector[F], b: Vector[F], out: Vector[F]) -> None:
    """The length sqrt(a * a + b * b) of each pair of halves."""
    for i in items(a.shape[0]):
        out[i] = math.hypot(a[i], b[i])


@kernel
def composed[F: T.fp](a: Vector[F], b: Vector[F], out: Matrix[F]) -> None:
    """8 functions of halves with no row of their own on most devices: 5 built from the functions the type has, and
    3 that run their own body in the type."""
    for i in items(a.shape[0]):
        out[0, i] = math.sinpi(a[i])
        out[1, i] = math.cospi(a[i])
        out[2, i] = math.tanpi(a[i])
        out[3, i] = math.atan2(a[i], b[i])
        out[4, i] = math.pow(a[i], b[i])
        out[5, i] = math.lambertw(a[i])
        out[6, i] = math.logaddexp(a[i], b[i])
        out[7, i] = math.erfinv(a[i] / 4.0)


@kernel
def unheld[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    """A function whose own body does not hold in a half type."""
    for i in items(x.shape[0]):
        out[i] = math.betaln(x[i], x[i])
