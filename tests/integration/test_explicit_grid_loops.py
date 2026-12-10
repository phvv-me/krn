import numpy as np

import krn
from krn import Blocks, Matrix, T, block, kernel


@kernel
def slab_sums(x: Matrix[T.f32], v: Matrix[T.f32], out: Matrix[T.f32], rows: int) -> None:
    """Each block's sum of its slab of `x` times each row of `v`.

    The loop over the rows of `v` holds a tile reduction in a kernel that reads its block's index."""
    first = block.index().x * rows
    slab = x[first : first + rows, :]
    for token in range(v.shape[0]):
        out[token, block.index().x] = (slab * v[token, :]).sum(axis=1).sum()


def test_a_loop_with_a_tile_reduction_keeps_the_launch_grid_of_a_kernel_that_reads_its_block_index() -> None:
    rng = np.random.default_rng(0)
    x, v = rng.standard_normal((16, 2048)).astype(np.float32), rng.standard_normal((3, 2048)).astype(np.float32)
    want = (v.astype(np.float64) @ x.astype(np.float64).T).reshape(3, 4, 4).sum(axis=2)
    for device in krn.devices():
        out = krn.zeros((3, 4), dtype=T.f32, device=device)
        launch = Blocks(4, threads=device.target.block_lanes(64))
        slab_sums(krn.tensor(x, device=device), krn.tensor(v, device=device), out, 4, launch=launch)
        np.testing.assert_allclose(out.numpy(), want, rtol=1e-4, atol=1e-3, err_msg=str(device))
