"""
A complex tensor takes the operators and the functions of krn.math, and c128 is refused where a target has no f64

`T.c64` is a pair of f32 parts, stored as NumPy stores complex64, so a complex array is launched as it is. A value takes
`+ - * /` with another complex value, with a real of the type of its parts or with a Python number; `.real`, `.imag`,
`.conj()` and `abs` read it, and `T.c64(real, imag)` builds one. The functions of `krn.math` that are closed over the
complex numbers take it under their own names, here `exp` and `sqrt`, with the branch cut of the square root chosen
by the sign of a zero imaginary part. `T.c128` has f64 parts, so a target without f64 refuses it by name.

Milestone: 2
Topics: complex numbers, branch cuts, target refusals
Needs: 207_numerics_number_protocols_on_the_host_and_in_kernels
"""

import logging

import numpy as np

import krn
from krn import Feature, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("212_numerics_compute_with_complex_values")


@kernel
def rotate_and_scale(z: Vector[T.c64], scale: T.vf32, out: Vector[T.c64], size: T.vf32) -> None:
    """Each value turned a quarter, scaled by a real and shifted by a Python number, with its modulus."""
    for i in items(z.shape[0]):
        turned = z[i] * T.c64(0.0, 1.0)
        out[i] = turned * scale[i] + 0.5
        size[i] = abs(z[i])


@kernel
def euler(angle: T.vf32, out: Vector[T.c64]) -> None:
    """e to the i times an angle, built from two parts and read back through the conjugate."""
    for i in items(angle.shape[0]):
        out[i] = math.exp(T.c64(0.0, angle[i])).conj()


@kernel
def roots(z: Vector[T.c64], out: Vector[T.c64]) -> None:
    for i in items(z.shape[0]):
        out[i] = math.sqrt(z[i])


@kernel
def wide_square(z: Vector[T.c128], out: Vector[T.c128]) -> None:
    for i in items(z.shape[0]):
        out[i] = z[i] * z[i]


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        _check_arithmetic(device, level)
        _check_euler(device, level)
        _check_branch_cut(device, level)
        _check_wide(device, level)


def _check_arithmetic(device: krn.host.Device, level: str) -> None:
    z = np.array([1 + 2j, -3 + 0.5j, 0.25 - 4j], np.complex64)
    scale = np.array([2.0, 0.5, -1.0], np.float32)
    out, size = np.zeros_like(z), np.zeros(3, np.float32)
    rotate_and_scale[device](z, scale, out, size)
    np.testing.assert_array_equal(out, z * np.complex64(1j) * scale + np.float32(0.5))
    np.testing.assert_allclose(size, np.abs(z), rtol=1e-6)
    log.info("%s z * i * scale + 0.5 matches NumPy bit for bit: %s", level, out.tolist())


def _check_euler(device: krn.host.Device, level: str) -> None:
    angle = np.array([0.0, np.pi / 2, np.pi], np.float32)
    turned = np.zeros(3, np.complex64)
    euler[device](angle, turned)
    np.testing.assert_allclose(turned, np.conj(np.exp(1j * angle.astype(np.float64))), atol=1e-6)
    log.info("%s conj(exp(i t)) lies on the unit circle: %s", level, np.round(turned, 3).tolist())


def _check_branch_cut(device: krn.host.Device, level: str) -> None:
    cut = np.array([complex(-4, 0.0), complex(-4, -0.0)], np.complex64)
    both = np.zeros(2, np.complex64)
    roots[device](cut, both)
    assert both[0].imag == 2.0 and both[1].imag == -2.0, both
    log.info("%s sqrt(-4 + 0i) is 2i and sqrt(-4 - 0i) is -2i: the zero's sign picks the side of the cut", level)


def _check_wide(device: krn.host.Device, level: str) -> None:
    wide = np.array([1 + 2j], np.complex128)
    squared = np.zeros_like(wide)
    if Feature.FLOAT64 in device.target.features:
        wide_square[device](wide, squared)
        assert squared[0] == -3 + 4j, squared
        log.info("%s c128 computes in f64 parts: (1 + 2i)**2 = %s", level, squared[0])
        return
    try:
        wide_square[device](wide, squared)
    except TargetError as error:
        assert "64-bit float" in str(error), str(error)
        log.info("%s c128 is refused by name: its parts are f64, which the target lacks", level)
    else:
        raise AssertionError("expected TargetError for c128")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
