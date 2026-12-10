import numpy as np

import krn
from krn import Matrix, T, block, kernel


@kernel
def doubled_tiles(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    """Twice each 8 by 8 tile of `a`: a grid of an eighth of its rows along y."""
    rows, cols = block.tile(8, 8)
    out[rows, cols] = a[rows, cols] + a[rows, cols]


@kernel
def tripled_tiles(a: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    """Three times each 8 by 8 tile of `a`, with plans of its own."""
    rows, cols = block.tile(8, 8)
    out[rows, cols] = a[rows, cols] + a[rows, cols] + a[rows, cols]


CALLS = ((doubled_tiles, 2, (60_000, 70_000, 80_000, 60_000, 70_000)), (tripled_tiles, 3, (70_000, 80_000, 60_000)))


def test_calls_on_both_sides_of_the_grid_a_device_launches_each_take_a_plan_that_runs_them() -> None:
    """A device that takes 65,535 blocks along y runs 60,000 to 80,000 tiles of rows in any order.

    A plan built where the grid fits lays one block a tile along y, and one built past the device folds its own grid
    onto x: the call after takes neither's grid for its own."""
    rng = np.random.default_rng(0)
    for device in krn.devices():
        for tiled, times, order in CALLS:
            for tiles in order:
                host = rng.standard_normal((8 * tiles, 8)).astype(np.float32)
                out = krn.zeros(host.shape, dtype=T.f32, device=device)
                tiled(krn.tensor(host, device=device), out)
                np.testing.assert_array_equal(out.numpy(), times * host, err_msg=f"{device}, {tiles} tiles")
