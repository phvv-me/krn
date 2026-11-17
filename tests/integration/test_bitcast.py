"""`bitcast` and `view` on every device `krn.devices()` lists: the bits of a value read as another type of the same
width, checked bit for bit against NumPy's reinterpretation of the same memory. The operands cover every class of value:
NaN payloads, signed zeros, infinities, subnormals and the extremes of each type. A width mismatch and a Python number
are
refused by name with their remedy. Float64 runs where the target has FLOAT64, and a target without it refuses the name
by name, which the test asserts."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

import krn
from krn import Const, Items, Matrix, Vector, bitcast, block, items, kernel
from krn import types as T
from krn.debug import capture
from krn.errors import CaptureError, TargetError
from krn.facts.targets import Feature


@kernel
def f32_bits(x: Vector[T.f32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = bitcast(x[i], T.u32)


@kernel
def u32_float(x: Vector[T.u32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = bitcast(x[i], T.f32)


@kernel
def f16_bits(x: Vector[T.f16], out: Vector[T.u16]) -> None:
    for i in items(x.shape[0]):
        out[i] = bitcast(x[i], T.u16)


@kernel
def u16_half(x: Vector[T.u16], out: Vector[T.f16]) -> None:
    for i in items(x.shape[0]):
        out[i] = bitcast(x[i], T.f16)


@kernel
def bf16_bits(x: Vector[T.bf16], out: Vector[T.u16]) -> None:
    for i in items(x.shape[0]):
        out[i] = bitcast(x[i], T.u16)


@kernel
def f64_bits(x: Vector[T.f64], out: Vector[T.u64]) -> None:
    for i in items(x.shape[0]):
        out[i] = bitcast(x[i], T.u64)


@kernel
def i32_bits(x: Vector[T.i32], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].view(T.u32)


@kernel
def view_matrix(x: Matrix[T.f32], out: Matrix[T.u32], m: Const[int], n: Const[int]) -> None:
    rows, cols = block.tile(m, n)
    out[rows, cols] = x[rows, cols].view(T.u32)


@kernel
def narrow_bits(x: Vector[T.f32], out: Vector[T.u16]) -> None:
    for i in items(x.shape[0]):
        out[i] = bitcast(x[i], T.u16)


@kernel
def literal_bits(out: Vector[T.u32]) -> None:
    for i in items(out.shape[0]):
        out[i] = bitcast(2.5, T.u32)


def edge_float32() -> np.ndarray:
    specials = np.array(
        [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 2.0**-149, -(2.0**-149), 2.0**-126, 3.4028234663852886e38],
        np.float32,
    )
    payload = np.array([0x7FC00001, 0xFFC12345, 0x7F800001], np.uint32).view(np.float32)
    random = np.random.default_rng(901).standard_normal(4000).astype(np.float32)
    return np.concatenate([specials, payload, random])


def test_float32_and_uint32_read_each_others_bits_on_every_device() -> None:
    x = edge_float32()
    bits = np.random.default_rng(902).integers(0, 2**32, 4000, dtype=np.uint64, endpoint=False).astype(np.uint32)
    for device in krn.devices():
        out = np.zeros(x.size, np.uint32)
        f32_bits[device](x, out, launch=Items(x.size))
        assert np.array_equal(out, x.view(np.uint32)), ("f32 to u32", device)
        back = np.zeros(bits.size, np.float32)
        u32_float[device](bits, back, launch=Items(bits.size))
        assert np.array_equal(back.view(np.uint32), bits), ("u32 to f32", device)


def test_float16_bfloat16_and_uint16_read_each_others_bits_on_every_device() -> None:
    half = np.random.default_rng(903).integers(0, 2**16, 4000, dtype=np.uint64, endpoint=False).astype(np.uint16)
    halves = half.view(np.float16)
    for device in krn.devices():
        out = np.zeros(halves.size, np.uint16)
        f16_bits[device](halves, out, launch=Items(halves.size))
        assert np.array_equal(out, half), ("f16 to u16", device)
        back = np.zeros(half.size, np.float16)
        u16_half[device](half, back, launch=Items(half.size))
        assert np.array_equal(back.view(np.uint16), half), ("u16 to f16", device)
        brain = half.view(bfloat16)
        out = np.zeros(brain.size, np.uint16)
        bf16_bits[device](brain, out, launch=Items(brain.size))
        assert np.array_equal(out, half), ("bf16 to u16", device)


def test_float64_and_integers_read_each_others_bits_where_the_target_has_them() -> None:
    rng = np.random.default_rng(904)
    doubles = np.concatenate([np.array([0.0, -0.0, np.inf, np.nan, 5e-324]), rng.standard_normal(2000)])
    doubles = doubles.astype(np.float64)
    signed = rng.integers(-(2**31), 2**31, 2000, dtype=np.int64, endpoint=False).astype(np.int32)
    for device in krn.devices():
        if Feature.FLOAT64 in device.target.features:
            out = np.zeros(doubles.size, np.uint64)
            f64_bits[device](doubles, out, launch=Items(doubles.size))
            assert np.array_equal(out, doubles.view(np.uint64)), ("f64 to u64", device)
        else:
            with pytest.raises(TargetError, match=r"f64 is not available on ") as refused:
                f64_bits[device](doubles, np.zeros(doubles.size, np.uint64), launch=Items(doubles.size))
            assert "Instead:" in str(refused.value), str(refused.value)
        out = np.zeros(signed.size, np.uint32)
        i32_bits[device](signed, out, launch=Items(signed.size))
        assert np.array_equal(out, signed.view(np.uint32)), ("i32 to u32 view", device)


def test_matrix_view_reads_the_bits_of_every_element_on_every_device() -> None:
    x = np.random.default_rng(905).standard_normal((32, 48)).astype(np.float32)
    x[0, :3] = [0.0, -0.0, np.nan]
    for device in krn.devices():
        out = np.zeros(x.shape, np.uint32)
        view_matrix[device](x, out, 16, 16)
        assert np.array_equal(out, x.view(np.uint32)), ("matrix view", device)


def test_a_width_mismatch_is_refused_by_name_with_the_remedy() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"bitcast needs types of one width") as refused:
            capture(narrow_bits, target=device)
        assert "convert the value with .to(u16)" in str(refused.value), str(refused.value)


def test_a_python_number_is_refused_by_name_with_the_remedy() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"bitcast takes a typed value") as refused:
            capture(literal_bits, target=device)
        assert "f32(x)" in str(refused.value), str(refused.value)
