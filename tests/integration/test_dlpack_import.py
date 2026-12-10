import numpy as np

import krn
from krn.errors import TargetError


def test_tensor_without_a_copy_views_only_on_a_device_that_shares_host_memory_and_names_the_copy_route() -> None:
    want = np.arange(4, dtype=np.float32)
    for device in krn.devices():
        try:
            view = krn.tensor(want, device=device, copy=False)
        except TargetError as refused:
            assert "krn.tensor(x" in str(refused), str(refused)
            continue
        assert device.shares_host, device
        np.testing.assert_array_equal(view.numpy(), want)


def test_the_named_copy_routes_round_trip_on_the_default_device() -> None:
    want = np.arange(12, dtype=np.float32).reshape(3, 4) * np.float32(0.5)
    np.testing.assert_array_equal(krn.tensor(np.from_dlpack(want.copy())).numpy(), want)
    np.testing.assert_array_equal(krn.tensor(np.from_dlpack(want.copy()), device=krn.device()).numpy(), want)
