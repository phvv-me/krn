"""The CUDA-named bit reinterpretations float_as_int, float_as_uint, int_as_float, uint_as_float, double_as_longlong
and longlong_as_double on every device `krn.devices()` lists, checked bit for bit against NumPy's reinterpretation of
the same memory: NaN payloads, signed zeros, infinities, subnormals and seeded random patterns. Float64 runs where the
target has FLOAT64; a target without it refuses the name, which the test asserts by name and by its remedy."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Feature


@kernel
def float_as_int_each(x: Vector[T.f32], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.float_as_int(x[i])


@kernel
def float_as_uint_each(x: Vector[T.f32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.float_as_uint(x[i])


@kernel
def int_as_float_each(x: Vector[T.i32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.int_as_float(x[i])


@kernel
def uint_as_float_each(x: Vector[T.u32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.uint_as_float(x[i])


@kernel
def double_as_longlong_each(x: Vector[T.f64], out: Vector[T.i64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.double_as_longlong(x[i])


@kernel
def longlong_as_double_each(x: Vector[T.i64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.longlong_as_double(x[i])


def f32_operands() -> np.ndarray:
    """Signed zeros, infinities, subnormals, quiet and signaling NaNs with payloads, and seeded random bit patterns."""
    random = np.random.default_rng(10).integers(0, 2**32, 4096, dtype=np.uint32).view(np.float32)
    edges = np.array([0.0, -0.0, 1.0, -2.5, np.inf, -np.inf, 1e-45, -1e-40, 1.1754942e-38, 3.4e38], np.float32)
    payloads = np.array([0x7FC01234, 0xFFC00001, 0x7F800001], np.uint32).view(np.float32)
    return np.concatenate([edges, payloads, random])


def f64_operands() -> np.ndarray:
    random = np.random.default_rng(11).integers(0, 2**64, 2048, dtype=np.uint64).view(np.float64)
    edges = np.array([0.0, -0.0, np.inf, np.nan, 5e-324, -2.2250738585072014e-308], np.float64)
    return np.concatenate([random, edges])


def test_f32_reinterpretations_are_bit_exact_on_every_device() -> None:
    x = f32_operands()
    bits = x.view(np.int32)
    for device in krn.devices():
        as_int = np.zeros(x.shape, np.int32)
        float_as_int_each[device](x, as_int, launch=Items(x.size))
        assert np.array_equal(as_int, bits)
        as_uint = np.zeros(x.shape, np.uint32)
        float_as_uint_each[device](x, as_uint, launch=Items(x.size))
        assert np.array_equal(as_uint, x.view(np.uint32))
        as_float = np.zeros(x.shape, np.float32)
        int_as_float_each[device](bits.copy(), as_float, launch=Items(x.size))
        assert np.array_equal(as_float.view(np.uint32), x.view(np.uint32))
        uint_as_float = np.zeros(x.shape, np.float32)
        uint_as_float_each[device](x.view(np.uint32).copy(), uint_as_float, launch=Items(x.size))
        assert np.array_equal(uint_as_float.view(np.uint32), x.view(np.uint32))


def test_f64_reinterpretations_are_bit_exact_where_the_target_has_float64() -> None:
    x = f64_operands()
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            as_long = np.zeros(x.shape, np.int64)
            double_as_longlong_each[device](x, as_long, launch=Items(x.size))
            assert np.array_equal(as_long, x.view(np.int64))
            as_double = np.zeros(x.shape, np.float64)
            longlong_as_double_each[device](x.view(np.int64).copy(), as_double, launch=Items(x.size))
            assert np.array_equal(as_double.view(np.int64), x.view(np.int64))
            continue
        for kernel_fn, operands in (
            (double_as_longlong_each, (x, np.zeros(x.shape, np.int64))),
            (longlong_as_double_each, (x.view(np.int64).copy(), np.zeros(x.shape, np.float64))),
        ):
            with pytest.raises(TargetError, match="is not available on") as refused:
                kernel_fn[device](*operands, launch=Items(x.size))
            assert "Instead:" in str(refused.value), str(refused.value)
