"""The invariance flags a request may ask for, on every device `krn.devices()` lists.

An elementwise float32 add claims every flag, so it runs under `invariance=TILING | BATCH` and its bits equal NumPy's
float32 addition. A float32 sum claims none, so it runs when no flag is requested and is refused by name under
`invariance=TILING`; a kernel that mixes the add with the sum is refused at the sum, not at the add.
"""

import numpy as np
import pytest

import krn
from krn import Invariance, Matrix, Tiles, Vector, block, configure, items, kernel, zeros
from krn import types as T
from krn.errors import TargetError


@kernel
def plus_one(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = x[i] + T.f32(1.0)


@kernel
def row_sum(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 32)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def sum_plus_one(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 32)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True) + T.f32(1.0)
    out[rows, slice(0, 1)] = total


def test_an_elementwise_float32_add_keeps_its_tiling_and_batch_bits_on_every_device() -> None:
    x = np.random.default_rng(3).standard_normal(64).astype(np.float32)
    for device in krn.devices():
        out = np.zeros(64, np.float32)
        with configure(invariance=Invariance.TILING | Invariance.BATCH):
            plus_one[device](x, out)
        np.testing.assert_array_equal(out, x + np.float32(1.0), err_msg=device.target.arch)


def test_a_float32_row_sum_runs_without_a_requested_flag_and_is_refused_by_name_under_tiling() -> None:
    x = np.ones((4, 32), np.float32)
    out = np.zeros((4, 1), np.float32)
    for device in krn.devices():
        row_sum[device](x, out, launch=Tiles(x.shape, (1, 32)))
        np.testing.assert_array_equal(out, np.full((4, 1), 32, np.float32), err_msg=device.target.arch)
        with (
            configure(invariance=Invariance.TILING),
            pytest.raises(TargetError, match="sum under invariance=tiling is not available on") as refused,
        ):
            row_sum[device](x, out, launch=Tiles(x.shape, (1, 32)))
        assert "canonical reduction order" in str(refused.value), str(refused.value)


def test_a_kernel_mixing_an_add_with_a_sum_is_limited_by_the_sum_on_every_device() -> None:
    x = np.ones((4, 32), np.float32)
    out = np.zeros((4, 1), np.float32)
    for device in krn.devices():
        with (
            configure(invariance=Invariance.TILING),
            pytest.raises(TargetError, match="sum under invariance=tiling is not available on"),
        ):
            sum_plus_one[device](x, out, launch=Tiles(x.shape, (1, 32)))
