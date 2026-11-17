"""The tile sizes of a configured kernel: a bracket `TileShape(...)` sets them by position, a call without it takes the
struct's defaults, and both give NumPy's result on every device `krn.devices()` lists. A TileShape of the wrong length
is refused by name."""

import numpy as np
import pytest

import krn
from krn.frontend.kernel import TileShape
from tests.kernels import tile_shape as kernels


def test_a_tile_shape_and_the_defaults_give_numpy_on_every_device() -> None:
    x = np.arange(256, dtype=np.float32).reshape(16, 16)
    for device in krn.devices():
        for name, fn in (
            ("TileShape(8, 8)", kernels.doubled[TileShape(8, 8)][device]),
            ("defaults", kernels.doubled[device]),
        ):
            out = np.zeros_like(x)
            fn(x, out)
            np.testing.assert_array_equal(out, x * np.float32(2), err_msg=f"{name} on {device}")


def test_a_tile_shape_of_the_wrong_length_is_refused_by_name() -> None:
    with pytest.raises(TypeError, match="TileShape takes 2 sizes"):
        kernels.doubled[TileShape(8)]
