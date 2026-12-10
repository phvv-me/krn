import numpy as np
import pytest

import krn
from krn import Blocks, Vector, grid, kernel, warp
from krn import types as T
from krn.debug import capture
from krn.errors import TargetError

FULL = 64


@kernel
def shift(x: T.f32, k: int) -> T.f32:
    for _ in range(k):
        x = x * 2.0
    return x


@kernel
def offset_by(x: T.f32, s: float) -> T.f32:
    return x + s


@kernel
def shift_entry(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    v = x[i]
    out[i] = shift(v, 16)


@kernel
def offset_entry(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    v = x[i]
    out[i] = offset_by(v, 3)


@kernel
def sum_f32(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    out[i] = warp.sum(x[i])


@kernel
def scaled(i: T.u32, k: int) -> T.u32:
    for _ in range(k):
        i = i * 2
    return i


@kernel
def scaled_entry(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = scaled(x[i], 3)


def test_an_int_parameter_takes_its_literal_as_an_integer_on_every_device() -> None:
    x = np.linspace(-1.0, 1.0, FULL, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            shift_entry(x, out, launch=Blocks(1, threads=FULL))
            assert np.array_equal(out, x * np.float32(65536.0)), (device.target.arch, out[:4])


def test_an_int_parameter_takes_the_integer_type_of_its_neighbour_on_every_device() -> None:
    x = np.random.default_rng(37).integers(0, 2**32, FULL, dtype=np.uint32)
    expected = (x.astype(np.uint64) << 3).astype(np.uint32)
    for device in krn.devices():
        with device:
            loop_bound = "hi=Const(type=Dtype(kind=<Kind.UINT: 'uint'>, bits=32"
            assert loop_bound in repr(capture(scaled_entry, target=device.target).body), device
            out = np.zeros_like(x)
            scaled_entry(x, out, launch=Blocks(1, threads=FULL))
            assert np.array_equal(out, expected), (device.target.arch, out[:4])


def test_a_float_parameter_takes_the_float_type_of_its_neighbour_on_every_device() -> None:
    x = np.linspace(-1.0, 1.0, FULL, dtype=np.float32)
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            offset_entry(x, out, launch=Blocks(1, threads=FULL))
            assert np.array_equal(out, x + np.float32(3.0)), (device.target.arch, out[:4])


def test_warp_sum_of_f32_totals_each_simdgroup_in_every_lane_on_every_device() -> None:
    values = np.random.default_rng(31).uniform(-1.0, 1.0, FULL).astype(np.float32)
    for device in krn.devices():
        with device:
            width = device.target.warp_size
            out = np.zeros(FULL, np.float32)
            if width == 1:
                with pytest.raises(TargetError, match=r"warp\.sum") as refused:
                    sum_f32(values, out, launch=Blocks(1, threads=FULL))
                assert "Instead" in str(refused.value), str(refused.value)
                continue
            expected = np.repeat(values.astype(np.float64).reshape(-1, width).sum(axis=1), width)
            sum_f32(values, out, launch=Blocks(1, threads=FULL))
            assert np.allclose(out, expected, rtol=1e-5, atol=1e-5), (device.target.arch, out[:4], expected[:4])
