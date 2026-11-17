"""`krn.tensor` shares a DLPack producer's memory only where the device can honor the producer, and copies every other
array. With `copy=False` it refuses the copy by name and names the route that copies. The zero-copy cases are in
test_dlpack_zero_copy.py."""

import numpy as np
import pytest

import krn
from krn.errors import TargetError


def test_tensor_refuses_an_unaligned_view_by_name_and_names_the_copy_route() -> None:
    with pytest.raises(TargetError) as caught:
        krn.tensor(np.zeros(4, np.float32), copy=False)
    assert "krn.tensor(x" in str(caught.value), str(caught.value)


def test_the_named_copy_routes_round_trip_on_the_default_device() -> None:
    want = np.arange(12, dtype=np.float32).reshape(3, 4) * np.float32(0.5)
    np.testing.assert_array_equal(krn.tensor(np.from_dlpack(want.copy())).numpy(), want)
    np.testing.assert_array_equal(krn.tensor(np.from_dlpack(want.copy()), device=krn.device()).numpy(), want)
