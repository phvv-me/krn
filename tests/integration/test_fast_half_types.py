"""The fast forms of `exp`, `log`, `sqrt`, `sin` and `cos` of a half on every device, against mpmath.

A half takes the fast float32 form of its device and rounds once. The gate of `krn.fast.math` is 10 places of the
type (owner, 2026-11-19). `exp`, `log` and `sqrt` hold it over a quarter of the codes of both halves. A vendor's
fast sine and cosine have a bound on the absolute error, not on the places: NVIDIA states 2**-20.5 within 2 pi and
none past 100 pi, and Metal's read an infinity and a NaN as zero. So they are held for an `f16` of a size of 2 pi at
most, where the bound is inside the gate (past it the cosine of the RTX 4090 is 253 places off near its zeros); a
`bf16` near zero and a larger argument are `krn.math`'s to compute.
A target that reads subnormals as zero is not asked for a subnormal operand or result."""

import numpy as np
import pytest

import krn

from ..helpers import elementary, half_exact
from ..helpers.exact_grid import Grid
from ..kernels.fast_callers import EACH

GATE = 10  # the places of its type a result of krn.fast.math may lie from the exact value rounded once
TURN = 6.2832  # 2 pi: the size up to which a vendor's fast sine and cosine stay inside the gate


def fast(device: krn.host.Device, name: str, x: np.ndarray) -> np.ndarray:
    """The fast function `name` of each element of `x` on a device: the dtype and shape of `x`."""
    out = np.zeros_like(x)
    EACH[name][device](x, out)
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
