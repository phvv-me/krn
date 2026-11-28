"""KernelBench level 1, problem 89 in Warp: the prefix sum of each row, one block of 256 threads per row walking the
row in 1024-value tiles. wp.tile_load reads a tile coalesced (zero past the row end), wp.tile_scan_inclusive scans it
across the block (CUB's BlockScan on CUDA), the row's carry is added and wp.tile_store writes it (nothing past the row
end), and the tile's last prefix carries into the next tile. Warp's tile programming model (docs/modules/tiles.rst,
warp 1.19). Nothing in the call synchronizes: Warp launches on the primary context, whose synchronize the harness
calls, and on the CPU a launch returns when it is done."""

import warp as wp
from kbench import setup

wp.set_module_options({"fast_math": False})
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"

TILE = 1024
THREADS = 256


@wp.kernel
def cumsum_kernel(x: wp.array2d(dtype=wp.float32), y: wp.array2d(dtype=wp.float32)):
    r = wp.tid()
    carry = wp.float32(0.0)
    for c in range(0, x.shape[1], TILE):
        prefix = wp.tile_scan_inclusive(wp.tile_load(x[r], shape=TILE, offset=c))
        wp.tile_store(y[r], prefix + wp.tile_full(TILE, carry, dtype=wp.float32), offset=c)
        carry += prefix[TILE - 1]


def cumsum(x: wp.array) -> wp.array:
    y = wp.empty_like(x)
    wp.launch_tiled(cumsum_kernel, dim=[x.shape[0]], inputs=[x, y], block_dim=THREADS, device=DEVICE)
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(cumsum)(wp.array(x, device=DEVICE)).numpy())
