import numpy as np
import pytest

from krn import Items

from ..helpers import half_exact
from ..helpers.exact_grid import Grid
from ..helpers.named_refusals import computing
from ..kernels import half_callers as callers

DIVISORS = (1.5, 14.0, -0.1, 4.0, 60000.0, 2.0**-24, 1.5, 14.0)


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_every_half_over_a_constant_is_the_exact_quotient_rounded_once_on_every_device(grid: Grid) -> None:
    x = np.arange(1 << 16, dtype=np.uint16).view(grid)
    with np.errstate(all="ignore"):
        quotients = np.stack([x.astype(np.float64) / float(grid(divisor)) for divisor in DIVISORS])
        want = quotients.astype(np.float32).astype(grid)
    for device in computing(grid):
        with device:
            out = np.zeros_like(want)
            callers.over_constants(x, out, launch=Items(x.size))
            for row, divisor in enumerate(DIVISORS):
                keep = half_exact.asked(device, x, quotients[row]) & ~(np.isnan(out[row]) & np.isnan(want[row]))
                other = keep & (out[row].view(np.uint16) != want[row].view(np.uint16))
                assert not other.any(), (device.target.arch, grid.__name__, divisor, int(other.sum()), x[other][:3])
