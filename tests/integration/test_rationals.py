"""Fractions of two integers, `T.q16` to `T.q128`, on every device `krn.devices()` lists.

A fraction holds a signed numerator and an unsigned denominator above zero of the same width, with no common factor.
Its host array is a record of the two integers, the numerator first. Every result is checked against Python's
`Fraction` of the same operands, part for part, so a result that is right but not in lowest terms fails. The
operators, the comparisons, the constructor, the conversions and the functions of `krn.math` that are closed over the
fractions are exact while the parts stay in the type, for a scalar and for each element of a tile. A zero divisor and
a zero denominator raise, as an integer division by zero does. A float does not convert to a fraction, which is
refused by name; a remainder and a sum of 2 widths are refused by the type checkers already, so no kernel here
writes one. The ends of the type are in tests/integration/test_rational_limits.py."""

import math as exact_math
from fractions import Fraction

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, block, items, kernel, math
from krn import types as T
from krn.errors import CaptureError

from ..helpers.rationals import Q32, Q64, fractions, parts, records, sample


@kernel
def operators(x: Vector[T.q64], y: Vector[T.q64], n: Vector[T.i32], out: Matrix[T.q64], flag: Matrix[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = x[i] + y[i]
        out[1, i] = x[i] - y[i]
        out[2, i] = x[i] * y[i]
        out[3, i] = x[i] / y[i]
        out[4, i] = -x[i] + 2
        out[5, i] = n[i] * x[i] - 1
        flag[0, i] = x[i] < y[i]
        flag[1, i] = x[i] <= y[i]
        flag[2, i] = x[i] > y[i]
        flag[3, i] = x[i] >= y[i]
        flag[4, i] = x[i] == y[i]
        flag[5, i] = x[i] != y[i]


@kernel
def functions(x: Vector[T.q64], y: Vector[T.q64], out: Matrix[T.q64]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = math.recip(y[i])
        out[1, i] = math.abs(x[i])
        out[2, i] = math.sign(x[i])
        out[3, i] = math.square(x[i])
        out[4, i] = math.floor(x[i])
        out[5, i] = math.ceil(x[i])
        out[6, i] = math.trunc(x[i])
        out[7, i] = math.round(x[i])
        out[8, i] = math.fmax(x[i], y[i])
        out[9, i] = math.fmin(x[i], y[i])
        out[10, i] = math.where(x[i] < y[i], x[i], y[i])


@kernel
def built(n: Vector[T.i32], den: Vector[T.i32], out: Matrix[T.q64], top: Vector[T.i32], low: Vector[T.u32]) -> None:
    for i in items(n.shape[0]):
        value = T.q64(n[i], den[i])
        out[0, i] = value
        out[1, i] = n[i].to(T.q64)
        top[i] = value.num
        low[i] = value.den


@kernel
def converted(x: Vector[T.q32], wide: Vector[T.q64], back: Vector[T.q32], real: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        wide[i] = x[i].to(T.q64)
        back[i] = wide[i].to(T.q32)
        real[i] = x[i].to(T.f32)


@kernel
def divided(x: Vector[T.q64], y: Vector[T.q64], out: Vector[T.q64]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] / y[i]


@kernel
def from_a_float(x: Vector[T.f32], out: Vector[T.q64]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.q64)


@kernel
def of_tiles(a: Matrix[T.q64], b: Matrix[T.q64], out: Matrix[T.q64], low: Matrix[T.q64], flag: Matrix[T.u1]) -> None:
    rows, cols = block.tile(8, 8)
    out[rows, cols] = a[rows, cols] * b[rows, cols] + a[rows, cols] / b[rows, cols] - 2
    low[rows, cols] = math.fmin(math.floor(a[rows, cols]), -b[rows, cols])
    flag[rows, cols] = a[rows, cols] < b[rows, cols]


@kernel
def by_a_scalar(x: Vector[T.q64], by: T.q64, out: Vector[T.q64]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * by + by


def test_the_operators_and_the_comparisons_of_fractions_are_exact_on_every_device() -> None:
    lefts, rights = sample(1), sample(2, zero=False)
    n = np.random.default_rng(3).integers(-9, 10, len(lefts)).astype(np.int32)
    pairs = list(zip(lefts, rights, strict=True))
    want = [
        [x + y for x, y in pairs], [x - y for x, y in pairs], [x * y for x, y in pairs], [x / y for x, y in pairs],
        [-x + 2 for x in lefts], [int(k) * x - 1 for k, x in zip(n, lefts, strict=True)],
    ]  # fmt: skip
    flags = [[x < y, x <= y, x > y, x >= y, x == y, x != y] for x, y in pairs]
    for device in krn.devices():
        out, flag = np.zeros((6, len(lefts)), Q64), np.zeros((6, len(lefts)), np.bool_)
        operators[device](records(lefts), records(rights), n, out, flag)
        assert [fractions(row) for row in out] == [parts(exact) for exact in want], device.target.arch
        assert flag.T.tolist() == flags, device.target.arch


def test_the_functions_closed_over_the_fractions_are_exact_on_every_device() -> None:
    lefts, rights = sample(4), sample(5, zero=False)
    pairs = list(zip(lefts, rights, strict=True))
    want = [
        [1 / y for y in rights], [abs(x) for x in lefts], [Fraction((x > 0) - (x < 0)) for x in lefts],
        [x * x for x in lefts],
        [Fraction(exact_math.floor(x)) for x in lefts], [Fraction(exact_math.ceil(x)) for x in lefts],
        [Fraction(exact_math.trunc(x)) for x in lefts], [Fraction(round(x)) for x in lefts],
        [max(x, y) for x, y in pairs], [min(x, y) for x, y in pairs], [x if x < y else y for x, y in pairs],
    ]  # fmt: skip
    for device in krn.devices():
        out = np.zeros((11, len(lefts)), Q64)
        functions[device](records(lefts), records(rights), out)
        assert [fractions(row) for row in out] == [parts(exact) for exact in want], device.target.arch


def test_a_fraction_is_built_in_lowest_terms_with_its_sign_on_the_numerator_on_every_device() -> None:
    n = np.array([6, -9, 10, 0, 7, -(2**20)], np.int32)
    dens = np.array([4, -12, -4, 5, 1, 2**10], np.int32)
    exact = [Fraction(int(num), int(den)) for num, den in zip(n, dens, strict=True)]
    for device in krn.devices():
        out, top, low = np.zeros((2, 6), Q64), np.zeros(6, np.int32), np.zeros(6, np.uint32)
        built[device](n, dens, out, top, low)
        assert fractions(out[0]) == parts(exact), device.target.arch
        assert fractions(out[1]) == [(int(num), 1) for num in n], device.target.arch
        assert list(zip(top.tolist(), low.tolist(), strict=True)) == parts(exact), device.target.arch


def test_a_fraction_converts_to_another_width_and_to_a_float_on_every_device() -> None:
    values = sample(6, top=100)
    held = records(values, Q32)
    for device in krn.devices():
        wide, back, real = np.zeros(len(values), Q64), np.zeros(len(values), Q32), np.zeros(len(values), np.float32)
        converted[device](held, wide, back, real)
        assert fractions(wide) == parts(values) and fractions(back) == parts(values), device.target.arch
        quotient = held["num"].astype(np.float32) / held["den"].astype(np.float32)
        assert np.array_equal(real, quotient), device.target.arch


def test_a_factory_of_fractions_holds_whole_numbers_over_one_on_every_device() -> None:
    for device in krn.devices():
        assert fractions(krn.zeros(3, dtype=T.q64, device=device).numpy()) == [(0, 1)] * 3, device.target.arch
        assert fractions(krn.full(2, -5, dtype=T.q32, device=device).numpy()) == [(-5, 1)] * 2, device.target.arch
        assert fractions(krn.arange(3, dtype=T.q64, device=device).numpy()) == [(0, 1), (1, 1), (2, 1)]


def test_a_zero_divisor_and_a_zero_denominator_raise_as_an_integer_division_by_zero_on_every_device() -> None:
    values = [Fraction(1, 2), Fraction(3)]
    n, dens = np.array([5, 3], np.int32), np.array([2, 0], np.int32)
    for device in krn.devices():
        with pytest.raises(ZeroDivisionError, match="item 1"):
            built[device](n, dens, np.zeros((2, 2), Q64), np.zeros(2, np.int32), np.zeros(2, np.uint32))
        with pytest.raises(ZeroDivisionError, match="item 1"):
            divided[device](records(values), records([Fraction(1), Fraction(0)]), np.zeros(2, Q64))


def test_a_float_does_not_convert_to_a_fraction_and_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match="a f32 value does not convert to q64"):
            from_a_float[device](np.zeros(2, np.float32), np.zeros(2, Q64))


def test_fraction_arithmetic_on_a_tile_is_the_arithmetic_of_each_element_on_every_device() -> None:
    lefts, rights = sample(7, top=40)[:64], sample(8, top=40, zero=False)[:64]
    pairs = list(zip(lefts, rights, strict=True))
    value = [x * y + x / y - 2 for x, y in pairs]
    least = [min(Fraction(exact_math.floor(x)), -y) for x, y in pairs]
    for device in krn.devices():
        out, low, flag = np.zeros((8, 8), Q64), np.zeros((8, 8), Q64), np.zeros((8, 8), np.bool_)
        of_tiles[device](records(lefts).reshape(8, 8), records(rights).reshape(8, 8), out, low, flag)
        assert fractions(out.reshape(-1)) == parts(value), device.target.arch
        assert fractions(low.reshape(-1)) == parts(least), device.target.arch
        assert flag.reshape(-1).tolist() == [x < y for x, y in pairs], device.target.arch


@pytest.mark.parametrize("factor", [Fraction(2, 3), Fraction(-7, 4), 3], ids=["a-fraction", "a-negative-one", "an-int"])
def test_a_fraction_scalar_parameter_takes_a_fraction_or_an_integer_on_every_device(factor: Fraction | int) -> None:
    values = sample(9, top=100)
    for device in krn.devices():
        out = np.zeros(len(values), Q64)
        by_a_scalar[device](records(values), factor, out)
        assert fractions(out) == parts([x * factor + factor for x in values]), device.target.arch


def test_a_fraction_argument_whose_part_is_past_the_type_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(OverflowError, match="takes i32, and 1099511627776 does not fit"):
            by_a_scalar[device](np.zeros(2, Q64), Fraction(2**40, 3), np.zeros(2, Q64))
