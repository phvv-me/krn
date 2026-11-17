"""Checked assertions on every device `krn.devices()` lists: an `assert` in a kernel passes for every lane that
satisfies it, and a failing lane raises AssertionError at the launch, so a wrong input is never returned as a result."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T


@kernel
def positive_only(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        assert x[i] > 0.0
        out[i] = 1.0 / x[i]


def test_an_assert_that_holds_on_every_lane_lets_the_launch_return_its_result_on_every_device() -> None:
    x = np.linspace(0.5, 4.0, 300, dtype=np.float32)
    for device in krn.devices():
        out = krn.zeros(300, dtype=T.f32, device=device)
        positive_only(krn.tensor(x, device=device), out, launch=Items(300))
        np.testing.assert_allclose(out.numpy(), 1.0 / x, rtol=1e-6)


def test_an_assert_that_fails_on_one_lane_raises_assertion_error_on_every_device() -> None:
    x = np.linspace(0.5, 4.0, 300, dtype=np.float32)
    x[42] = 0.0
    for device in krn.devices():
        with pytest.raises(AssertionError):
            positive_only(krn.tensor(x, device=device), krn.zeros(300, dtype=T.f32, device=device), launch=Items(300))
            device.sync()
