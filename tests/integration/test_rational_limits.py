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
    for i in items(x):
        out[0, i] = T.q64(1, den[i])
        out[1, i] = x[i] * T.q64(1, 2)
        out[2, i] = x[i] + x[i]
        out[3, i] = math.floor(-x[i])
        flag[i] = x[i] < T.q64(1, 2)


@kernel
def ordered(x: Vector[T.q64], y: Vector[T.q64], flag: Vector[T.u1]) -> None:
    for i in items(x):
        flag[i] = x[i] < y[i]


@kernel
def summed(x: Vector[T.q64], y: Vector[T.q64], out: Vector[T.q64]) -> None:
    for i in items(x):
        out[i] = x[i] + y[i]


def test_a_denominator_holds_the_unsigned_range_of_its_width_on_every_device() -> None:
    values = [Fraction(1, 1_500_000_000), Fraction(-7, 2_147_483_647), Fraction(5, 4_294_967_295)]
    dens = np.array([3_000_000_000, 4_294_967_295, 4_294_967_294], np.uint32)
    small = [Fraction(1, int(den)) for den in dens]
    want = [small, [x / 2 for x in values], [x + x for x in values], [Fraction(exact_math.floor(-x)) for x in values]]
    for device in krn.devices():
        with device:
            out, flag = np.zeros((4, 3), Q64), np.zeros(3, np.bool_)
            halved(records(values), dens, out, flag)
            assert [fractions(row) for row in out] == [parts(exact) for exact in want], device.target.arch
            assert flag.tolist() == [x < Fraction(1, 2) for x in values], device.target.arch


def test_a_part_that_leaves_the_type_raises_and_is_never_computed_in_a_wider_one_on_every_device() -> None:
    lefts, rights = [Fraction(1, 2), Fraction(2**20 + 1, 2**20)], [Fraction(1, 3), Fraction(2**20 + 3, 2**20 + 1)]
    for device in krn.devices():
        with device:
            with pytest.raises(OverflowError, match="item 1"):
                ordered(records(lefts), records(rights), np.zeros(2, np.bool_))
            with pytest.raises(OverflowError, match="item 1"):
                summed(records(lefts), records(rights), np.zeros(2, Q64))
            flag, out = np.zeros(1, np.bool_), np.zeros(1, Q64)
            ordered(records(lefts[:1]), records(rights[:1]), flag)
            summed(records(lefts[:1]), records(rights[:1]), out)
            assert not flag[0] and fractions(out) == [(5, 6)], (device.target.arch, flag, out)
