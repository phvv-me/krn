"""
A fraction of two integers is exact where a float rounds, and a tensor of them is a record of the two parts

`T.q64` is a numerator and a denominator of 32 bits each, kept in lowest terms with the sign on the numerator, so two
equal fractions hold the same bits. NumPy has no such type, so its array is a record of the two integers. A fraction
takes `+ - * /` and the comparisons with another fraction, with an integer of the type of its parts or with a Python
integer, `T.q64(num, den)` builds one, `.num` and `.den` read it, and `.to(T.f32)` rounds it once. The functions of
`krn.math` that are closed over the fractions take it under their own names, here `floor`. The sum of 1 / k from 1 to 10
is 7381 / 2520 exactly, where the same sum in float32 is off in its last place, and a zero divisor raises as an integer
division by zero does.

Milestone: 2
Topics: rational numbers, exact arithmetic, records as host arrays
Needs: 207_numerics_number_protocols_on_the_host_and_in_kernels
"""

import logging
from fractions import Fraction

import numpy as np

import krn
from krn import Vector, items, kernel, math
from krn import types as T

log = logging.getLogger("213_numerics_compute_with_exact_fractions")
FRACTIONS = np.dtype([("num", np.int32), ("den", np.int32)])  # the host array of a `T.q64` tensor


@kernel
def harmonic(count: T.vi32, exact: Vector[T.q64], rounded: T.vf32) -> None:
    """The sum of 1 / k for k from 1 to each count, as a fraction and in float32."""
    for i in items(count.shape[0]):
        total = T.q64(0, 1)
        nearly = T.f32(0.0)
        for k in range(1, 11):
            if k <= count[i]:
                total = total + T.q64(1, k)
                nearly = nearly + 1.0 / T.f32(k)
        exact[i] = total
        rounded[i] = nearly


@kernel
def split(x: Vector[T.q64], whole: Vector[T.q64], rest: Vector[T.q64], below_half: T.vu1) -> None:
    """Each fraction as its floor and what is left, and whether what is left is under a half."""
    for i in items(x.shape[0]):
        whole[i] = math.floor(x[i])
        rest[i] = x[i] - whole[i]
        below_half[i] = rest[i] * 2 < 1


@kernel
def inverted(x: Vector[T.q64], out: Vector[T.q64]) -> None:
    for i in items(x.shape[0]):
        out[i] = 1 / x[i]


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        _check_harmonic(device, level)
        _check_split(device, level)
        _check_zero(device, level)


def _fractions(held: np.ndarray) -> list[Fraction]:
    return [Fraction(int(num), int(den)) for num, den in zip(held["num"], held["den"], strict=True)]


def _check_harmonic(device: krn.host.Device, level: str) -> None:
    count = np.array([1, 2, 5, 10], np.int32)
    exact, rounded = np.zeros(4, FRACTIONS), np.zeros(4, np.float32)
    harmonic[device](count, exact, rounded)
    sums = [sum(Fraction(1, k) for k in range(1, int(n) + 1)) for n in count]
    assert _fractions(exact) == sums, exact
    assert (int(exact["num"][3]), int(exact["den"][3])) == (7381, 2520), exact[3]
    assert rounded[3] != np.float32(7381 / 2520), rounded[3]
    log.info("%s 1 + 1/2 + ... + 1/10 is %s exactly; float32 gives %.9g", level, sums[3], rounded[3])


def _check_split(device: krn.host.Device, level: str) -> None:
    x = np.zeros(3, FRACTIONS)
    x["num"], x["den"] = [7, -7, 9], [2, 3, 4]
    whole, rest, below = np.zeros_like(x), np.zeros_like(x), np.zeros(3, np.bool_)
    split[device](x, whole, rest, below)
    assert _fractions(whole) == [3, -3, 2] and _fractions(rest) == [Fraction(1, 2), Fraction(2, 3), Fraction(1, 4)]
    assert below.tolist() == [False, False, True], below
    log.info("%s -7/3 is its floor %s plus %s", level, _fractions(whole)[1], _fractions(rest)[1])


def _check_zero(device: krn.host.Device, level: str) -> None:
    x = np.zeros(2, FRACTIONS)
    x["num"], x["den"] = [3, 0], [4, 1]
    try:
        inverted[device](x, np.zeros_like(x))
    except ZeroDivisionError as error:
        log.info("%s 1 / (0/1) raises: %s", level, str(error).splitlines()[0])
    else:
        raise AssertionError("expected ZeroDivisionError for the reciprocal of zero")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
