"""A launch touches the same compatibility names on its cold capture and on a launch served from the plan cache, on
every device `krn.devices()` lists, and the result matches NumPy in float64."""

import numpy as np

import krn
from krn.compiler.touched import recording

from ..kernels import touched as kernels


def test_a_cached_launch_touches_what_its_cold_capture_touched() -> None:
    x = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    for device in krn.devices():
        with recording() as cold:
            first = kernels.exp_of[device](x).numpy()
        with recording() as warm:
            second = kernels.exp_of[device](x).numpy()
        np.testing.assert_allclose(first, np.exp(x.astype(np.float64)), rtol=1e-5)
        np.testing.assert_array_equal(first, second)
        assert cold, device  # which operations exp touches is each device's version of it
        assert cold == warm
