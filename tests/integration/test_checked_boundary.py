"""A checked operation that overflows stops its lane before the dependent store, on every device `krn.devices()` lists.

The overflowing lane raises `OverflowError` once the launch completes, keeps the write that came before the checked add,
and writes nothing after it; the other lanes write their sums. One failing lane is the only error, so the case claims
no order between failures.
"""

import numpy as np
import pytest

import krn
from krn import Items, Vector, grid, kernel, math
from krn import types as T

LANES = 300


@kernel
def checked_then_store(a: Vector[T.i32], b: Vector[T.i32], y: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < a.shape[0]:
        y[i] = 10
        total = math.checked_add(a[i], b[i])
        y[i] = total


def test_an_overflowing_checked_add_raises_before_its_dependent_store_on_every_device() -> None:
    a = np.full(LANES, 5, np.int32)
    b = np.full(LANES, 7, np.int32)
    a[1], b[1] = np.iinfo(np.int32).max, 1
    want = np.where(np.arange(LANES) == 1, 10, 12).astype(np.int32)
    for device in krn.devices():
        y = krn.zeros(LANES, dtype=T.i32, device=device)
        with pytest.raises(OverflowError, match="i32 addition overflows"):
            checked_then_store(krn.tensor(a, device=device), krn.tensor(b, device=device), y, launch=Items(LANES))
            device.sync()
        np.testing.assert_array_equal(y.numpy(), want, err_msg=device.target.arch)
