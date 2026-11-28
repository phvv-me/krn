import numpy as np
import pytest

import krn
from krn import Items, T

from ..helpers.example_kernels import saxpy

LAUNCHES = 50


@pytest.mark.hardware
def test_repeated_launch_reuses_the_plan_its_first_call_compiled() -> None:
    for device in krn.devices():
        n = 64
        x = np.arange(n, dtype=np.float32)
        dx = krn.tensor(x, device=device)
        dy = krn.tensor(np.ones(n, dtype=np.float32), device=device)
        launcher = device.launcher(saxpy, Items(n))
        first_ir, first_lowered = launcher.plan(launcher.arguments(T.f32(2.0), dx, dy))
        for _ in range(LAUNCHES):
            saxpy[device](T.f32(2.0), dx, dy, launch=Items(n))
            ir, lowered = launcher.plan(launcher.arguments(T.f32(2.0), dx, dy))
            assert device.launcher(saxpy, Items(n)) is launcher, f"{device.token} built a second launcher for saxpy"
            assert ir is first_ir and lowered is first_lowered, (
                f"{device.token} captured or compiled saxpy again on a repeated launch"
            )
        device.sync()
        np.testing.assert_allclose(dy.numpy(), 1.0 + LAUNCHES * 2.0 * x, rtol=1e-5, atol=1e-5)
