"""Launch and placement on every device `krn.devices()` lists: a host call copies its arrays to the device and back, a
call on device tensors runs where they live, and `run_on_all_devices` gives each device its own copy of the arrays."""

import numpy as np

import krn
from krn import Items, Vector, empty_like, items, kernel
from krn import types as T
from krn.runtime.launcher import take_launch_device


@kernel
def scaled_sum(a, x, y):
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = a * x[i] + y[i]
    return out


@kernel
def square_plus_one(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * x[i] + 1


def test_a_call_on_device_tensors_runs_where_they_live() -> None:
    x = np.linspace(-2, 2, 1000, dtype=np.float32)
    for device in krn.devices():
        result = scaled_sum(2.5, krn.tensor(x, device=device), krn.tensor(x, device=device))
        assert result.device == device
        np.testing.assert_allclose(result.numpy(), np.float32(3.5) * x, rtol=1e-6)


def test_a_host_call_copies_its_arrays_to_the_default_device_and_returns_a_device_tensor() -> None:
    x = np.linspace(-2, 2, 1000, dtype=np.float32)
    result = scaled_sum(2.5, x, x)
    assert result.device == krn.device()
    np.testing.assert_allclose(result.numpy(), np.float32(3.5) * x, rtol=1e-6)


def test_each_extent_launches_exactly_its_own_items_on_every_device() -> None:
    for device in krn.devices():
        for size in (0, 1, 257, 1000):
            x = np.arange(size, dtype=np.float32)
            np.testing.assert_array_equal(
                scaled_sum(2.0, krn.tensor(x, device=device), krn.tensor(x, device=device)).numpy(), 3 * x
            )


def test_run_on_all_devices_gives_each_device_its_own_copy_and_leaves_the_host_arrays_alone() -> None:
    x = np.linspace(-2, 2, 1000, dtype=np.float32)
    untouched = np.zeros_like(x)
    results = square_plus_one.run_on_all_devices(x, untouched)
    assert not untouched.any()
    assert len(results) == len(list(krn.devices()))
    for outputs in results.values():
        np.testing.assert_allclose(outputs["out"], x * x + 1, rtol=1e-6)


def test_a_launch_on_device_tensors_writes_the_output_tensor_it_was_given() -> None:
    x = np.arange(300, dtype=np.float32)
    for device in krn.devices():
        out = krn.zeros(300, dtype=T.f32, device=device)
        square_plus_one(krn.tensor(x, device=device), out, launch=Items(300))
        np.testing.assert_allclose(out.numpy(), x * x + 1, rtol=1e-6)


def test_a_launch_that_returns_nothing_records_the_device_it_ran_on() -> None:
    x = np.arange(300, dtype=np.float32)
    for device in krn.devices():
        out = krn.zeros(300, dtype=T.f32, device=device)
        square_plus_one(krn.tensor(x, device=device), out, launch=Items(300))
        assert take_launch_device() is device
        assert take_launch_device() is None
        np.testing.assert_allclose(out.numpy(), x * x + 1, rtol=1e-6)
