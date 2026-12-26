import numpy as np

import krn
from krn import Matrix, Tiles, block, kernel
from krn import types as T

VALUES = np.arange(1, 31, dtype=np.float32).reshape(5, 6)
OTHER = (np.arange(31, 61, dtype=np.float32).reshape(5, 6) * 0.5).astype(np.float32)


@kernel
def tile_add(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].ein("m n, m n -> m n", b[rows, cols], op="add")


@kernel
def tile_subtract(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = a[rows, cols].ein("m n, m n -> m n", b[rows, cols], op="subtract")


def test_tile_add_and_subtract_match_numpy_on_every_device() -> None:
    a, b = VALUES.astype(np.float64), OTHER.astype(np.float64)
    for device in krn.devices():
        with device:
            for label, fn, want in (("add", tile_add, a + b), ("subtract", tile_subtract, a - b)):
                out = np.zeros((5, 6), np.float32)
                fn(VALUES, OTHER, out, launch=Tiles(out.shape, (4, 8)))
                np.testing.assert_allclose(out, want, rtol=1e-6, atol=1e-6, err_msg=f"{label} on {device}")
