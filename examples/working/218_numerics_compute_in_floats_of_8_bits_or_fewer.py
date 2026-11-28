"""
A float of 8 bits or fewer computes by a table of every code, or through float32 once

`T.f8e4m3fn` has 256 codes and `T.f4e2m1` has 16, so an operator and a basic function of such a value is a table of
its result for every code, built when the kernel is captured from the exact result rounded once to the type. The
rounding is the one a conversion to the type makes: to nearest with a tie to the even code, and the largest finite
value past the range. So 7 / 3 in `f8e4m3fn` is 2.25, the neighbor of 2.333 on a grid whose step there is 0.25, and
3 - 0.5 in `f4e2m1`, which lies midway between 2 and 3, is 2. A function with no table, such as `j0`, computes in
float32 and rounds once to the type, and the kernel is warned when it is compiled that the function has no form
for the type.

Milestone: 2
Topics: narrow floats, constant tables, emulated types, rounding
Needs: 207_numerics_number_protocols_on_the_host_and_in_kernels
"""

import logging
import warnings

import ml_dtypes
import numpy as np

import krn
from krn import Vector, items, kernel, math
from krn import types as T

log = logging.getLogger("218_numerics_compute_in_floats_of_8_bits_or_fewer")
F8, F4 = ml_dtypes.float8_e4m3fn, ml_dtypes.float4_e2m1fn


@kernel
def eight(a: Vector[T.f8e4m3fn], b: Vector[T.f8e4m3fn], ratio: Vector[T.f8e4m3fn], length: Vector[T.f8e4m3fn]) -> None:
    """The quotient of 2 values and the length of the vector they form, each in `f8e4m3fn`."""
    for i in items(a.shape[0]):
        ratio[i] = a[i] / b[i]
        length[i] = math.sqrt(a[i] * a[i] + b[i] * b[i])


@kernel
def four(a: Vector[T.f4e2m1], b: Vector[T.f4e2m1], difference: Vector[T.f4e2m1], larger: T.vu1) -> None:
    for i in items(a.shape[0]):
        difference[i] = a[i] - b[i]
        larger[i] = a[i] > b[i]


@kernel
def bessel(a: Vector[T.f8e4m3fn], out: Vector[T.f8e4m3fn]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.j0(a[i])


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        _check_eight(device, level)
        _check_four(device, level)
        _check_emulated(device, level)


def _check_eight(device: krn.host.Device, level: str) -> None:
    a, b = np.array([7.0, 3.0, 1.5], F8), np.array([3.0, 4.0, 2.25], F8)
    ratio, length = np.zeros(3, F8), np.zeros(3, F8)
    eight[device](a, b, ratio, length)
    assert ratio.astype(np.float64).tolist() == [2.25, 0.75, 0.6875], ratio
    # each step rounds in the type: 7 * 7 is 49, which is 48 on a grid whose step there is 4, 48 + 9 is 56, and
    # its root 7.48 is 7.5; 9 + 16 is 25, which is 24, and its root 4.9 is 5
    assert length.astype(np.float64).tolist()[:2] == [7.5, 5.0], length
    log.info("%s 7 / 3 in f8e4m3fn is %s, and the length of (3, 4) is %s", level, float(ratio[0]), float(length[1]))


def _check_four(device: krn.host.Device, level: str) -> None:
    a, b = np.array([3.0, 6.0, 0.5], F4), np.array([0.5, -6.0, 1.0], F4)
    difference, larger = np.zeros(3, F4), np.zeros(3, np.bool_)
    four[device](a, b, difference, larger)
    # 2.5 is midway between 2 and 3 and goes to the even code; 12 is past the range, whose end is 6
    assert difference.astype(np.float64).tolist() == [2.0, 6.0, -0.5], difference
    assert larger.tolist() == [True, True, False], larger
    log.info("%s 3 - 0.5 in f4e2m1 is %s, and 6 + 6 is held at %s", level, float(difference[0]), float(difference[1]))


def _check_emulated(device: krn.host.Device, level: str) -> None:
    a, out = np.ones(2, F8), np.zeros(2, F8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bessel[device](a, out)
    # j0(1) is 0.7652, and the grid of f8e4m3fn steps by 0.0625 there
    assert out.astype(np.float64).tolist() == [0.75, 0.75], out
    told = [str(warning.message) for warning in caught if "form on" in str(warning.message)]
    assert told, [str(warning.message) for warning in caught]
    log.info("%s j0(1) in f8e4m3fn is %s, with the warning: %s", level, float(out[0]), told[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
