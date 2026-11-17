"""The C-named rounding and scaling functions lrint, lround, nearbyint and scalbn on every device `krn.devices()` lists,
checked against NumPy in float64: ties at every half integer (to even for lrint and nearbyint, away from zero for
lround), seeded random values, and the scaling by a power of two with an integer exponent. Every device runs them in
float32, which is the dtype each name takes on all targets."""

import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T


@kernel
def lrint_each(x: Vector[T.f32], out: Vector[T.i64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.lrint(x[i])


@kernel
def lround_each(x: Vector[T.f32], out: Vector[T.i64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.lround(x[i])


@kernel
def nearbyint_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.nearbyint(x[i])


@kernel
def scalbn_each(x: Vector[T.f32], n: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.scalbn(x[i], n[i])


def operands() -> np.ndarray:
    halves = np.arange(-12.0, 12.5, 0.5, dtype=np.float32)
    random = np.random.default_rng(31).uniform(-1000.0, 1000.0, 2048).astype(np.float32)
    return np.concatenate([halves, random])


def test_rounding_names_match_numpy_on_every_device() -> None:
    x = operands()
    x64 = x.astype(np.float64)
    ties_to_even = np.rint(x64)
    ties_away = np.where(x64 < 0.0, -np.floor(-x64 + 0.5), np.floor(x64 + 0.5))
    for device in krn.devices():
        lrint = np.zeros(x.shape, np.int64)
        lrint_each[device](x, lrint, launch=Items(x.size))
        assert np.array_equal(lrint, ties_to_even.astype(np.int64))
        lround = np.zeros(x.shape, np.int64)
        lround_each[device](x, lround, launch=Items(x.size))
        assert np.array_equal(lround, ties_away.astype(np.int64))
        near = np.zeros_like(x)
        nearbyint_each[device](x, near, launch=Items(x.size))
        assert np.array_equal(near, ties_to_even.astype(np.float32))
        exponent = np.random.default_rng(32).integers(-20, 21, x.size).astype(np.int32)
        scaled = np.zeros_like(x)
        scalbn_each[device](x, exponent, scaled, launch=Items(x.size))
        assert np.array_equal(scaled, np.ldexp(x64, exponent).astype(np.float32))
