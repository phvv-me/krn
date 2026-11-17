"""Returned arrays from a broadcast and from a row reduction are right on every device, for a ragged row length

A kernel that returns a new array can add a row vector to every row, which broadcasts it, and can return a row softmax,
which reduces each row and writes the normalized row back. Both are run on rows of seven columns, one lane short of a
tile of eight, and each result is checked against NumPy on every device the session lists: the broadcast bit for bit,
the softmax within a few float32 spacings of a float64 reference. Each input stays unchanged.

Milestone: 1
Topics: returned arrays, broadcast of a row vector, row reduction, ragged tiles, inputs left unchanged
Needs: 105_language_write_elementwise_array_kernels
"""

import logging

import numpy as np

import krn
from krn import Matrix, Vector, block, empty_like, kernel
from krn import types as T

log = logging.getLogger("101_language_return_broadcast_and_row_reductions")


@kernel
def add_row_bias(x: Matrix[T.f32], bias: Vector[T.f32]) -> Matrix[T.f32]:
    y = empty_like(x)
    rows, cols = block.tile(1, 8)
    y[rows, cols] = x[rows, cols] + bias[cols]
    return y


@kernel
def row_softmax(x: Matrix[T.f32]) -> Matrix[T.f32]:
    y = empty_like(x)
    rows, cols = block.tile(1, 8)
    values = x[rows, cols]
    weights = (values - values.max(keepdims=True)).exp()
    y[rows, cols] = weights / weights.sum(axis=1, keepdims=True)
    return y


def softmax_reference(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.float64)
    e = np.exp(v - v.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    rng = np.random.default_rng(5)
    x = rng.uniform(-2, 2, (3, 7)).astype(np.float32)  # seven columns in a tile of eight
    bias = rng.uniform(-1, 1, 7).astype(np.float32)
    level = f"[device {device.target.arch}]"
    before = x.copy()
    shifted = add_row_bias[device](krn.tensor(x, device=device), krn.tensor(bias, device=device)).numpy()
    np.testing.assert_array_equal(shifted, x + bias)
    log.info("%s the broadcast row bias is returned bit for bit: %s", level, shifted[0, :3].tolist())

    weights = row_softmax[device](krn.tensor(x, device=device)).numpy()
    spacing = np.spacing(softmax_reference(x).astype(np.float32)).astype(np.float64)
    error = np.abs(weights.astype(np.float64) - softmax_reference(x))
    assert np.all(error <= 4 * spacing), float(error.max())
    np.testing.assert_allclose(weights.sum(axis=1), np.ones(3), rtol=2**-20)
    log.info("%s the row softmax of seven columns agrees with the float64 reference", level)
    np.testing.assert_array_equal(x, before)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
