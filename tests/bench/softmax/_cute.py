"""KernelBench level 1, problem 23 in CuTe DSL: the softmax of each row, one block per row. Each thread folds its
columns into a running (max, scaled sum) a vector at a time; a warp, then the block, merges the states, and every
thread writes its normalized columns. The optimized softmax of the CuTe DSL notebooks
(notebooks/3_kernels/01_softmax.ipynb at b2f249acd), with dynamic loops for long rows and the exponential at full
precision, its loads and stores moved by the 128-bit tiled copy of the elementwise_add example
(cute/ampere/kernel/elementwise/elementwise_add.py), so a thread moves four contiguous columns per instruction; a row
whose length is not a multiple of four takes the 32-bit atom. The block
is as wide as the row's vectors, from one warp up to 1024 threads, so a short row keeps its lanes busy and a long one
has enough loads in flight. Each shape is compiled once with TVM-FFI, so a call passes torch tensors straight to the
launch on torch's current stream; row offsets are 64-bit."""

from functools import cache

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from kbench import setup

WARP = 32
UNROLL = 4
LOWEST = -3.4028235e38


def merge(peak, total, other_peak, other_total):
    """The (max, sum of exp(x - max)) state of two sets of values, rescaled onto their common maximum."""
    new_peak = cute.math.max(peak, other_peak)
    return new_peak, total * cute.math.exp(peak - new_peak) + other_total * cute.math.exp(other_peak - new_peak)


@cute.kernel
def softmax_kernel(
    x: cute.Tensor, y: cute.Tensor, tiled: cute.TiledCopy, threads: cutlass.Constexpr, width: cutlass.Constexpr
):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    cols = x.shape[1]
    tile = threads * width
    gx = cute.zipped_divide(x[row, None], (tile,))
    gy = cute.zipped_divide(y[row, None], (tile,))
    tiles = cute.size(gx, mode=[1])
    thread = tiled.get_slice(tid)
    peaks = cutlass.Array(cutlass.Float32, threads // WARP, space=cutlass.AddressSpace.smem)
    totals = cutlass.Array(cutlass.Float32, threads // WARP, space=cutlass.AddressSpace.smem)
    peak = cutlass.Float32(LOWEST)
    total = cutlass.Float32(0.0)
    for t in cutlass.range(tiles, unroll=UNROLL):
        if t * tile + tid * width < cols:
            src = thread.partition_S(gx[None, t])
            values = cute.make_fragment_like(src)
            cute.copy(tiled, src, values)
            v = values.load()
            top = cute.math.max(peak, v.reduce(cute.ReductionOp.MAX, LOWEST, 0))
            total = total * cute.math.exp(peak - top) + cute.math.exp(v - top).reduce(cute.ReductionOp.ADD, 0.0, 0)
            peak = top
    for offset in [16, 8, 4, 2, 1]:
        peak, total = merge(
            peak, total, cute.arch.shuffle_sync_down(peak, offset), cute.arch.shuffle_sync_down(total, offset)
        )
    if tid % WARP == 0:
        peaks[tid // WARP] = peak
        totals[tid // WARP] = total
    cute.arch.barrier()
    if tid == 0:
        for w in cutlass.range_constexpr(1, threads // WARP):
            peaks[0], totals[0] = merge(peaks[0], totals[0], peaks[w], totals[w])
    cute.arch.barrier()
    row_peak = peaks[0]
    row_total = totals[0]
    for t in cutlass.range(tiles, unroll=UNROLL):
        if t * tile + tid * width < cols:
            src = thread.partition_S(gx[None, t])
            values = cute.make_fragment_like(src)
            cute.copy(tiled, src, values)
            values.store(cute.math.exp(values.load() - row_peak) / row_total)
            cute.copy(tiled, values, thread.partition_D(gy[None, t]))


@cute.jit
def launch_softmax(x: cute.Tensor, y: cute.Tensor, stream, threads: cutlass.Constexpr, width: cutlass.Constexpr):
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), x.element_type, num_bits_per_copy=32 * width)
    tiled = cute.make_tiled_copy_tv(atom, cute.make_layout(threads), cute.make_layout(width))
    softmax_kernel(x, y, tiled, threads, width).launch(grid=(x.shape[0], 1, 1), block=(threads, 1, 1), stream=stream)


@cache
def compiled(threads: int, width: int):
    shape = (cute.sym_int32(), cute.sym_int32(divisibility=width))
    rows = make_fake_compact_tensor(cutlass.Float32, shape, stride_order=(1, 0), assumed_align=4 * width)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(launch_softmax, rows, rows, stream, threads, width, options="--enable-tvm-ffi")


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    width = 4 if x.shape[1] % 4 == 0 else 1
    compiled(min(1024, max(WARP, 1 << (x.shape[1] // width - 1).bit_length())), width)(x, y)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: CuTe DSL needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
