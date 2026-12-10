import numpy as np
import pytest

import krn

from ..helpers import elementary, half_exact
from ..helpers.exact_grid import Grid
from ..kernels.fast_callers import EACH

GATE = 10
TURN = 6.2832


def fast(device: krn.host.Device, name: str, x: np.ndarray) -> np.ndarray:
    """The fast function `name` of each element of `x` on a device: the dtype and shape of `x`."""
    with device:
        out = np.zeros_like(x)
        EACH[name](x, out)
        return out


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_the_fast_exp_log_and_sqrt_of_a_half_are_within_the_gate_on_every_device(grid: Grid) -> None:
    x = np.arange(0, 65536, 4, dtype=np.uint16).view(grid)
    for name in ("exp", "log", "sqrt"):
        want = elementary.wanted(name, x, grid)
        for device in krn.devices():
            keep = half_exact.asked(device, x, want.astype(np.float64))
            apart = elementary.places(fast(device, name, x)[keep], want[keep])
            assert apart.max(initial=0) <= GATE, (device.target.arch, name, x[keep][apart > GATE][:3])


def test_the_fast_sine_and_cosine_of_an_f16_within_one_turn_are_within_the_gate_on_every_device() -> None:
    codes = np.arange(0, 65536, 4, dtype=np.uint16).view(np.float16)
    x = codes[np.abs(codes.astype(np.float64)) <= TURN]
    for name in ("sin", "cos"):
        want = elementary.wanted(name, x, np.float16)
        for device in krn.devices():
            keep = half_exact.asked(device, x, want.astype(np.float64))
            apart = elementary.places(fast(device, name, x)[keep], want[keep])
            assert apart.max(initial=0) <= GATE, (device.target.arch, name, x[keep][apart > GATE][:3])
