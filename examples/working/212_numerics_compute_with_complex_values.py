"""
A complex tensor takes the operators and the functions of krn.math, and c128 is refused where a target has no f64

`T.c64` is a pair of f32 parts, stored as NumPy stores complex64, so a complex array is launched as it is. A value takes
`+ - * /` with another complex value, with a real of the type of its parts or with a Python number; `.real`, `.imag`,
`math.conj` and `abs` read it, and `T.c64(real, imag)` builds one. The functions of `krn.math` that are closed over the
complex numbers take it under their own names, here `exp` and `sqrt`, with the branch cut of the square root chosen by
the sign of a zero imaginary part. `T.c128` has f64 parts, so a target without f64 refuses it by name. `T.c32` has f16
parts: NumPy has no such type, so its array is a record of two float16, four bytes an element. Its operators are the
half precision arithmetic of the parts. A function with no `c32` form refuses it by name, so the kernel converts to
`c64` and back, which rounds each part once.

Milestone: 2
Topics: complex numbers, branch cuts, target refusals
Needs: 207_numerics_number_protocols_on_the_host_and_in_kernels
"""

import logging

import numpy as np

import krn
from krn import Feature, items, kernel, math
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("212_numerics_compute_with_complex_values")
HALF_COMPLEX = np.dtype([("real", np.float16), ("imag", np.float16)])


@kernel
def rotate_and_scale(z: T.vc64, scale: T.vf32, out: T.vc64, size: T.vf32) -> None:
    """Each value turned a quarter, scaled by a real and shifted by a Python number, with its modulus."""
    for i in items(z):
        turned = z[i] * T.c64(0.0, 1.0)
        out[i] = turned * scale[i] + 0.5
        size[i] = abs(z[i])


@kernel
def euler(angle: T.vf32, out: T.vc64) -> None:
    """e to the i times an angle, built from two parts and read back through the conjugate."""
    for i in items(angle):
        out[i] = math.conj(math.exp(T.c64(0.0, angle[i])))


@kernel
def roots(z: T.vc64, out: T.vc64) -> None:
    for i in items(z):
        out[i] = math.sqrt(z[i])


@kernel
def wide_square(z: T.vc128, out: T.vc128) -> None:
    for i in items(z):
        out[i] = z[i] * z[i]


@kernel
def half_turn(z: T.vc32, turned: T.vc32, root: T.vc32) -> None:
    """Each value turned a quarter in half precision, and its square root, taken in `c64` by the kernel's own
    conversion: a function with no `c32` form refuses a `c32` value by name."""
    for i in items(z):
        turned[i] = z[i] * T.c32(0.0, 1.0)
        root[i] = math.sqrt(z[i].to(T.c64)).to(T.c32)


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        _check_arithmetic(device, level)
        _check_euler(device, level)
        _check_branch_cut(device, level)
        _check_wide(device, level)
        _check_halves(device, level)


def _check_arithmetic(device: krn.host.Device, level: str) -> None:
    with device:
        z = np.array([1 + 2j, -3 + 0.5j, 0.25 - 4j], np.complex64)
        scale = np.array([2.0, 0.5, -1.0], np.float32)
        out, size = np.zeros_like(z), np.zeros(3, np.float32)
        rotate_and_scale(z, scale, out, size)
        np.testing.assert_array_equal(out, z * np.complex64(1j) * scale + np.float32(0.5))
        np.testing.assert_allclose(size, np.abs(z), rtol=1e-6)
        log.info("%s z * i * scale + 0.5 matches NumPy bit for bit: %s", level, out.tolist())


def _check_euler(device: krn.host.Device, level: str) -> None:
    with device:
        angle = np.array([0.0, np.pi / 2, np.pi], np.float32)
        turned = np.zeros(3, np.complex64)
        euler(angle, turned)
        np.testing.assert_allclose(turned, np.conj(np.exp(1j * angle.astype(np.float64))), atol=1e-6)
        log.info("%s conj(exp(i t)) lies on the unit circle: %s", level, np.round(turned, 3).tolist())


def _check_branch_cut(device: krn.host.Device, level: str) -> None:
    with device:
        cut = np.array([complex(-4, 0.0), complex(-4, -0.0)], np.complex64)
        both = np.zeros(2, np.complex64)
        roots(cut, both)
        assert both[0].imag == 2.0 and both[1].imag == -2.0, both
        log.info("%s sqrt(-4 + 0i) is 2i and sqrt(-4 - 0i) is -2i: the zero's sign picks the side of the cut", level)


def _check_wide(device: krn.host.Device, level: str) -> None:
    with device:
        wide = np.array([1 + 2j], np.complex128)
        squared = np.zeros_like(wide)
        if Feature.FLOAT64 in device.target.features:
            wide_square(wide, squared)
            assert squared[0] == -3 + 4j, squared
            log.info("%s c128 computes in f64 parts: (1 + 2i)**2 = %s", level, squared[0])
            return
        try:
            wide_square(wide, squared)
        except TargetError as error:
            assert "64-bit float" in str(error), str(error)
            log.info("%s c128 is refused by name: its parts are f64, which the target lacks", level)
        else:
            raise AssertionError("expected TargetError for c128")


def _check_halves(device: krn.host.Device, level: str) -> None:
    with device:
        z = np.zeros(3, HALF_COMPLEX)
        z["real"], z["imag"] = [3.0, -4.0, 0.25], [4.0, 0.0, -1.5]
        turned, root = np.zeros_like(z), np.zeros_like(z)
        half_turn(z, turned, root)
        assert np.array_equal(turned["real"], -z["imag"]) and np.array_equal(turned["imag"], z["real"]), turned
        exact = np.sqrt(z["real"].astype(np.float64) + 1j * z["imag"])
        assert np.array_equal(root["real"], exact.real.astype(np.float16)), root
        assert np.array_equal(root["imag"], exact.imag.astype(np.float16)), root
        log.info("%s c32 holds 4 bytes a value: sqrt(3 + 4i) = %s, the c64 root rounded once", level, root[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
