"""A data-dependent length as a returned capacity array beside a device count, on every device `krn.devices()` lists:
the first `count` slots hold the selected values in some order, the slots past them keep their fill, and the count
matches NumPy's count of the positive values. The no-hidden-sync claim is proven by type only: the count comes back as
a device tensor, not a Python number. No sync trace or timing is measured."""

import numpy as np
import pytest

import krn
from krn import Vector, atomic, full, items, kernel
from krn import types as T


@kernel
def keep_positive(x: Vector[T.i32]) -> tuple[Vector[T.i32], Vector[T.i32]]:
    packed = full(x.shape, 0, dtype=T.i32)
    count = full(1, 0, dtype=T.i32)
    for i in items(x.shape[0]):
        if x[i] > 0:
            packed[atomic.add(count, 0, 1)] = x[i]
    return packed, count


@pytest.mark.parametrize("values", [[3, -1, 4, 0, 1, -5, 9], [-1, -2, 0], [1, 2, 3, 4, 5], [7]])
def test_a_length_comes_back_as_a_device_count_beside_its_capacity_array(values: list[int]) -> None:
    x = np.array(values, np.int32)
    for device in krn.devices():
        returned = device.launcher(keep_positive)(krn.tensor(x, device=device))
        assert isinstance(returned, tuple)
        packed, count = returned
        assert isinstance(packed, krn.Tensor) and isinstance(count, krn.Tensor)
        length = int(count.numpy()[0])
        assert packed.numpy().shape == x.shape
        assert length == np.count_nonzero(x > 0)
        np.testing.assert_array_equal(np.sort(packed.numpy()[:length]), np.sort(x[x > 0]))
        assert not packed.numpy()[length:].any()
