"""The ends of a fraction type, on every device `krn.devices()` lists.

The denominator of a `q64` is a u32, so it holds values past the i32 of the numerator, up to 4294967295, and the
operators stay exact there. A product or a sum of parts that leaves the 32 bits of a part raises OverflowError, in
a comparison too: nothing is computed in a wider type. Every result is checked against Python's `Fraction`.
"""

import math as exact_math
from fractions import Fraction

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel, math
from krn import types as T

from ..helpers.rationals import Q64, fractions, parts, records


@kernel
def halved(x: Vector[T.q64], den: Vector[T.u32], out: Matrix[T.q64], flag: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = T.q64(1, den[i])
        out[1, i] = x[i] * T.q64(1, 2)
        out[2, i] = x[i] + x[i]
        out[3, i] = math.floor(-x[i])
        flag[i] = x[i] < T.q64(1, 2)


@kernel
def ordered(x: Vector[T.q64], y: Vector[T.q64], flag: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        flag[i] = x[i] < y[i]


@kernel
def summed(x: Vector[T.q64], y: Vector[T.q64], out: Vector[T.q64]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] + y[i]


def test_a_denominator_holds_the_unsigned_range_of_its_width_on_every_device() -> None:
    # 3000000000 and 4294967295 are past the i32 of the numerator and inside the u32 of the denominator
    values = [Fraction(1, 1_500_000_000), Fraction(-7, 2_147_483_647), Fraction(5, 4_294_967_295)]
    dens = np.array([3_000_000_000, 4_294_967_295, 4_294_967_294], np.uint32)
    small = [Fraction(1, int(den)) for den in dens]
    want = [small, [x / 2 for x in values], [x + x for x in values], [Fraction(exact_math.floor(-x)) for x in values]]
    for device in krn.devices():
        out, flag = np.zeros((4, 3), Q64), np.zeros(3, np.bool_)
        halved[device](records(values), dens, out, flag)
        assert [fractions(row) for row in out] == [parts(exact) for exact in want], device.target.arch
        assert flag.tolist() == [x < Fraction(1, 2) for x in values], device.target.arch


def test_a_part_that_leaves_the_type_raises_and_is_never_computed_in_a_wider_one_on_every_device() -> None:
    # the products across of the second pair are 2**40, past the 32 bits of a q64's parts; the first pair stays inside
    lefts, rights = [Fraction(1, 2), Fraction(2**20 + 1, 2**20)], [Fraction(1, 3), Fraction(2**20 + 3, 2**20 + 1)]
    for device in krn.devices():
        with pytest.raises(OverflowError, match="item 1"):
            ordered[device](records(lefts), records(rights), np.zeros(2, np.bool_))
        with pytest.raises(OverflowError, match="item 1"):
            summed[device](records(lefts), records(rights), np.zeros(2, Q64))
        flag, out = np.zeros(1, np.bool_), np.zeros(1, Q64)
        ordered[device](records(lefts[:1]), records(rights[:1]), flag)
        summed[device](records(lefts[:1]), records(rights[:1]), out)
        assert not flag[0] and fractions(out) == [(5, 6)], (device.target.arch, flag, out)
