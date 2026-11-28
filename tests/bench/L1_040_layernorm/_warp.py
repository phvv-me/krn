"""KernelBench level 1, problem 40 in Warp: each sample (flattened to N values) is split over up to 256 blocks of 256
threads, so a long sample fills the device and a short one takes one block. Three tiled kernels: each block adds its
1024-value tiles (wp.tile_load, zero past the sample end) and reduces them with wp.tile_sum; the second rebuilds the
mean from the partials and sums the centered squares of the lanes inside the sample; the third normalizes and stores.
Warp's tile programming model (docs/modules/tiles.rst, warp 1.19). Nothing in the call synchronizes: Warp launches on
the primary context, whose synchronize the harness calls, and on the CPU a launch returns when it is done."""

import warp as wp
from kbench import setup

wp.set_module_options({"fast_math": False})
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"

TILE = 1024
THREADS = 256
MAX_PARTS = 256
PER_PART = 16384  # the fewest values a block streams before a sample is split further


@wp.func
def sample_total(partials: wp.array2d(dtype=wp.float32), b: int):
    return wp.tile_sum(wp.tile_load(partials[b], shape=MAX_PARTS, offset=0))[0]


@wp.func
def centered_square(v: wp.float32, mean: wp.float32, lane: int, left: int) -> wp.float32:
    """The square of v - mean, or zero for a lane past the sample end (`left` values remain from the tile start)."""
    d = v - mean
    return wp.where(lane < left, d * d, wp.float32(0.0))


@wp.kernel
def sums_kernel(x: wp.array2d(dtype=wp.float32), part_sum: wp.array2d(dtype=wp.float32)):
    b, p = wp.tid()
    parts = part_sum.shape[1]
    acc = wp.tile_zeros(shape=TILE, dtype=wp.float32)
    for c in range(p * TILE, x.shape[1], TILE * parts):
        acc += wp.tile_load(x[b], shape=TILE, offset=c)
    wp.tile_store(part_sum[b], wp.tile_sum(acc), offset=p)


@wp.kernel
def squares_kernel(
    x: wp.array2d(dtype=wp.float32),
    part_sum: wp.array2d(dtype=wp.float32),
    part_sq: wp.array2d(dtype=wp.float32),
):
    b, p = wp.tid()
    parts = part_sum.shape[1]
    n = x.shape[1]
    mean = wp.tile_full(TILE, sample_total(part_sum, b) / wp.float32(n), dtype=wp.float32)
    lanes = wp.tile_arange(TILE, dtype=int)
    acc = wp.tile_zeros(shape=TILE, dtype=wp.float32)
    for c in range(p * TILE, n, TILE * parts):
        values = wp.tile_load(x[b], shape=TILE, offset=c)
        acc += wp.tile_map(centered_square, values, mean, lanes, wp.tile_full(TILE, n - c, dtype=int))
    wp.tile_store(part_sq[b], wp.tile_sum(acc), offset=p)


@wp.kernel
def normalize_kernel(
    x: wp.array2d(dtype=wp.float32),
    part_sum: wp.array2d(dtype=wp.float32),
    part_sq: wp.array2d(dtype=wp.float32),
    y: wp.array2d(dtype=wp.float32),
):
    b, p = wp.tid()
    parts = part_sum.shape[1]
    n = x.shape[1]
    mean = sample_total(part_sum, b) / wp.float32(n)
    rstd = 1.0 / wp.sqrt(sample_total(part_sq, b) / wp.float32(n) + 1e-5)
    for c in range(p * TILE, n, TILE * parts):
        centered = wp.tile_load(x[b], shape=TILE, offset=c) - wp.tile_full(TILE, mean, dtype=wp.float32)
        wp.tile_store(y[b], centered * rstd, offset=c)


def layernorm(x: wp.array) -> wp.array:
    batch, n = x.shape
    parts = min(MAX_PARTS, -(-n // PER_PART))
    part_sum = wp.empty((batch, parts), dtype=wp.float32, device=DEVICE)
    part_sq = wp.empty((batch, parts), dtype=wp.float32, device=DEVICE)
    y = wp.empty_like(x)
    grid = [batch, parts]
    wp.launch_tiled(sums_kernel, dim=grid, inputs=[x, part_sum], block_dim=THREADS, device=DEVICE)
    wp.launch_tiled(squares_kernel, dim=grid, inputs=[x, part_sum, part_sq], block_dim=THREADS, device=DEVICE)
    wp.launch_tiled(normalize_kernel, dim=grid, inputs=[x, part_sum, part_sq, y], block_dim=THREADS, device=DEVICE)
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(layernorm)(wp.array(x.reshape(x.shape[0], -1), device=DEVICE)).numpy().reshape(x.shape))
