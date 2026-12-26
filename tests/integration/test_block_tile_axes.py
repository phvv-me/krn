import numpy as np

import krn
from krn import Matrix, Tiles, block, kernel
from krn import types as T


@kernel
def tile_copy(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(4, 8)
    out[rows, cols] = x[rows, cols]


def test_a_tile_grid_longer_than_a_gpu_launches_along_y_copies_every_row_on_every_device() -> None:
    values = np.arange(300_000 * 6, dtype=np.float32).reshape(300_000, 6)
    for device in krn.devices():
        with device:
            out = np.zeros_like(values)
            tile_copy(values, out, launch=Tiles(out.shape, (4, 8)))
            np.testing.assert_array_equal(out, values, err_msg=str(device))
