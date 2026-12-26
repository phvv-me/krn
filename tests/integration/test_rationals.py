from fractions import Fraction

import numpy as np

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T

from ..helpers.rationals import Q64, fractions, parts


@kernel
def built(n: Vector[T.i32], den: Vector[T.i32], out: Matrix[T.q64], top: Vector[T.i32], low: Vector[T.u32]) -> None:
    for i in items(n):
        value = T.q64(n[i], den[i])
        out[0, i] = value
        out[1, i] = n[i].to(T.q64)
        top[i] = value.num
        low[i] = value.den


def test_a_fraction_is_built_in_lowest_terms_with_its_sign_on_the_numerator_on_every_device() -> None:
    n = np.array([6, -9, 10, 0, 7, -(2**20)], np.int32)
    dens = np.array([4, -12, -4, 5, 1, 2**10], np.int32)
    exact = [Fraction(int(num), int(den)) for num, den in zip(n, dens, strict=True)]
    for device in krn.devices():
        with device:
            out, top, low = np.zeros((2, 6), Q64), np.zeros(6, np.int32), np.zeros(6, np.uint32)
            built(n, dens, out, top, low)
            assert fractions(out[0]) == parts(exact), device.target.arch
            assert fractions(out[1]) == [(int(num), 1) for num in n], device.target.arch
            assert list(zip(top.tolist(), low.tolist(), strict=True)) == parts(exact), device.target.arch
