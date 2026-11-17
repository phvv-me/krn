"""Normalization over rows that hold positive infinities, and over an empty query batch, on every device: a row whose
maximum is +inf raises ValueError (the shift inf - inf executes), and a batch of zero rows returns an empty array. The
NaN, all -inf and finite-with-(-inf) rows are in test_tile_softmax_edges.py."""

import numpy as np
import pytest

import krn
from krn import Matrix, Tiles, block, kernel
from krn import types as T


@kernel
def softmax_f32(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 64)
    out[rows, cols] = x[rows, cols].softmax(axis=1)


@kernel
def softmax_eight(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4), slice(0, 8)
    out[rows, cols] = x[rows, cols].softmax(axis=1)


def test_a_row_with_one_or_several_positive_infinities_raises_value_error_on_every_device() -> None:
    base = np.random.default_rng(21).uniform(-4.0, 4.0, (4, 64)).astype(np.float32)
    for columns in ((3,), (3, 9)):
        x = base.copy()
        x[1, list(columns)] = np.inf
        for device in krn.devices():
            with pytest.raises(ValueError, match=r"row with a \+inf score"):
                softmax_f32[device](x, np.zeros_like(x))
                device.sync()


def test_an_empty_query_batch_returns_an_empty_array_on_every_device() -> None:
    x = np.zeros((0, 8), np.float32)
    for device in krn.devices():
        out = np.zeros((0, 8), np.float32)
        softmax_eight[device](x, out, launch=Tiles(x.shape, (4, 8)))
        assert out.shape == (0, 8), str(device.target.arch)
