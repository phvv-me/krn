import numpy as np

import krn
from krn import Matrix, Vector, items, kernel, math
from krn import types as T


@kernel
def literals(z: Vector[T.c64], x: Vector[T.f32], out: Matrix[T.c64]) -> None:
    """Each row of `out` is one place a complex literal stands."""
    for i in items(z):
        out[0, i] = z[i] * 1j
        out[1, i] = (2 + 3j) - z[i]
        out[2, i] = x[i] * 1j + 0.5
        out[3, i] = -1j
        out[4, i] = math.pow(z[i], 0.5j)
        out[5, i] = z[i] / (1 - 1j) + 2j * 2


def values(count: int, seed: int = 2) -> np.ndarray:
    """A seeded array of dtype complex64 and shape (count,), with normal parts."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(count) + 1j * rng.standard_normal(count)).astype(np.complex64)


def test_a_complex_literal_takes_the_type_of_the_value_beside_it_on_every_device() -> None:
    z, x = values(256), np.random.default_rng(8).standard_normal(256).astype(np.float32)
    wide = z.astype(np.complex128)
    wants = [wide * 1j, (2 + 3j) - wide, x * 1j + 0.5, np.full(256, -1j), wide**0.5j, wide / (1 - 1j) + 4j]
    for device in krn.devices():
        with device:
            out = np.zeros((len(wants), z.size), np.complex64)
            literals(z, x, out)
            for row, want in enumerate(wants):
                assert np.allclose(out[row], want, rtol=2e-5, atol=2e-6), (device.target.arch, row)
