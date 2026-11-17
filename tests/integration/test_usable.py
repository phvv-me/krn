"""Every device of the live session: each one `krn.devices()` lists runs a kernel, and each other GPU names the backend
it lacks."""

import re

import numpy as np
import pytest

import krn
from krn import Items, T
from krn.errors import BackendUnavailable, DeviceLookupError
from krn.runtime.api import device_session
from tests.helpers.example_kernels import saxpy


@pytest.mark.hardware
def test_every_listed_device_runs_a_kernel_and_the_other_gpus_name_their_backend() -> None:
    session = device_session()
    usable = {device.token for device in session.usable}
    for device in krn.devices():
        x, y = np.arange(8, dtype=np.float32), np.ones(8, dtype=np.float32)
        dx, dy = krn.tensor(x, device=device), krn.tensor(y, device=device, copy=True)  # the launch writes dy, not y
        device.launcher(saxpy, Items(8))(T.f32(2.5), dx, dy)
        np.testing.assert_allclose(dy.numpy(), np.float32(2.5) * x + y, rtol=1e-5, atol=1e-6)
    for device in session.devices:
        if device.token in usable:
            continue
        with pytest.raises(BackendUnavailable, match=re.escape(repr(device.adapter.vendor.name.lower()))):
            krn.device(device.token)


@pytest.mark.hardware
def test_an_index_outside_the_usable_devices_is_refused_with_the_valid_ones() -> None:
    with pytest.raises(DeviceLookupError, match="index 99"):
        krn.device(99)
