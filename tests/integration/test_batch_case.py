"""One row alone and the same row inside a batch of eight give identical bits on every device `krn.devices()` lists, for
the operations whose invariance registry claims BATCH: an elementwise float32 add and a float32 row max, on 11 and 1000
columns. A sum, a mean and a product claim nothing, so `invariance=BATCH` refuses each by name and compares nothing.
"""

import re

import numpy as np
import pytest

import krn
from krn import Invariance, Matrix, Tiles, Vector, block, configure, items, kernel, math
from krn import types as T
from krn.errors import TargetError


@kernel
def row_max(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        m = T.f32(-math.inf)
        for j in range(x.shape[1]):
            m = max(m, x[i, j])
        out[i] = m


@kernel
def plus_one(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 32)
    out[rows, cols] = x[rows, cols] + T.f32(1.0)


@kernel
def row_sum(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 32)
    out[rows, slice(0, 1)] = x[rows, cols].sum(axis=1, keepdims=True)


@kernel
def row_mean(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 32)
    out[rows, slice(0, 1)] = x[rows, cols].mean(axis=1, keepdims=True)


@kernel
def row_prod(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(1, 32)
    out[rows, slice(0, 1)] = x[rows, cols].prod(axis=1, keepdims=True)


def test_a_row_keeps_its_bits_in_a_batch_of_eight_on_every_device() -> None:
    for columns in (11, 1000):
        batch = np.random.default_rng(columns).standard_normal((8, columns)).astype(np.float32)
        alone = batch[3:4].copy()
        for device in krn.devices():
            with configure(invariance=Invariance.BATCH):
                max_alone, max_batch = np.zeros(1, np.float32), np.zeros(8, np.float32)
                row_max[device](alone, max_alone)
                row_max[device](batch, max_batch)
                add_alone, add_batch = np.zeros((1, columns), np.float32), np.zeros((8, columns), np.float32)
                plus_one[device](alone, add_alone, launch=Tiles(alone.shape, (1, 32)))
                plus_one[device](batch, add_batch, launch=Tiles(batch.shape, (1, 32)))
            label = f"{device.target.arch} {columns} columns"
            np.testing.assert_array_equal(max_alone.view(np.uint32), max_batch[3:4].view(np.uint32), err_msg=label)
            np.testing.assert_array_equal(max_batch[3], batch[3].max(), err_msg=label)
            np.testing.assert_array_equal(add_alone.view(np.uint32), add_batch[3:4].view(np.uint32), err_msg=label)
            np.testing.assert_array_equal(add_batch, batch + np.float32(1.0), err_msg=label)


def test_a_row_max_over_a_row_cut_by_one_column_is_a_different_problem_on_every_device() -> None:
    row = np.full((1, 11), -5.0, np.float32)
    row[0, -1] = 9.0
    for device in krn.devices():
        full, cut = np.zeros(1, np.float32), np.zeros(1, np.float32)
        row_max[device](row, full)
        row_max[device](row[:, :-1].copy(), cut)
        assert full[0] == 9.0 and cut[0] == -5.0, (device.target.arch, full, cut)


def test_a_sum_a_mean_and_a_product_are_refused_under_batch_by_name_on_every_device() -> None:
    refusals = [(row_sum, "sum"), (row_prod, "prod"), (row_mean, "sum")]
    x = np.ones((8, 32), np.float32)
    for device in krn.devices():
        for kernel_fn, name in refusals:
            with (
                configure(invariance=Invariance.BATCH),
                pytest.raises(TargetError, match=re.escape(f"{name} under invariance=batch is not available on")),
            ):
                kernel_fn[device](x, np.zeros((8, 1), np.float32), launch=Tiles(x.shape, (1, 32)))
