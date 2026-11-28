import numpy as np
import pytest

import krn

from ..helpers import elementary, half_exact
from ..helpers.exact_grid import Grid

NAMES = ("exp", "log", "sqrt", "sin", "tanh")
MORE = (
    "exp2",
    "exp10",
    "expm1",
    "log2",
    "log10",
    "log1p",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "asinh",
    "acosh",
    "atanh",
    "cbrt",
    "rsqrt",
    "recip",
    "erf",
)
GATE = 0.01


def far(device: krn.host.Device, name: str, x: np.ndarray, want: np.ndarray) -> np.ndarray:
    """The operands whose result of `name` on a device misses the gate, subnormal operands and results left out.

    x: any real dtype, shape (n,); want: a float dtype, shape (n,). The answer is the dtype of `x`, shape (m,)."""
    asked = elementary.ordinary(want) & (
        elementary.ordinary(x) if x.dtype.kind == "f" or x.dtype == want.dtype else True
    )
    got = elementary.ran(device, name, x, want.dtype.type)
    return x[asked][elementary.missed(got[asked], want[asked], GATE)]


@pytest.mark.parametrize("grid", [np.float32, np.float64])
def test_a_function_of_a_float32_or_a_float64_is_within_the_gate_on_every_device(grid: Grid) -> None:
    x = elementary.reals(grid, 4)
    wants = {name: elementary.wanted(name, x, grid) for name in NAMES}
    for device in (device for device in krn.devices() if elementary.computes(device, grid)):
        for name in NAMES:
            off = far(device, name, x, wants[name])
            assert off.size == 0, (device.target.arch, grid.__name__, name, off[:3])


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_a_basic_function_of_a_half_is_within_the_gate_on_every_code_on_every_device(grid: Grid) -> None:
    x = np.arange(65536, dtype=np.uint16).view(grid)
    for name in NAMES:
        want = np.array(half_exact.function(grid, name, x), grid)
        for device in krn.devices():
            off = far(device, name, x, want)
            assert off.size == 0, (device.target.arch, name, off[:3])


@pytest.mark.parametrize("grid", half_exact.GRIDS)
def test_20_more_functions_of_a_half_are_within_the_gate_on_a_quarter_of_its_codes_on_every_device(grid: Grid) -> None:
    x = np.arange(0, 65536, 4, dtype=np.uint16).view(grid)
    for name in MORE:
        want = elementary.wanted(name, x, grid)
        for device in krn.devices():
            off = far(device, name, x, want)
            assert off.size == 0, (device.target.arch, name, off[:3])
