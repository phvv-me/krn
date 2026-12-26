from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def computed_in_a_byte(
    a: Vector[T.c8],
    b: Vector[T.c8],
    out: Vector[T.c8],
    turned: Vector[T.c8],
    size: Vector[T.f4e2m1],
    same: Vector[T.u1],
) -> None:
    """The arithmetic of every pair of `c8` values."""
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
