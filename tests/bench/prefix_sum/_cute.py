"""KernelBench level 1, problem 89 in CuTe DSL: the cumulative sum of each row, one block per row. The block walks its
row in chunks of ITEMS values per thread, each thread owning ITEMS contiguous values: it loads them with the
128-bit tiled copy of the CuTe DSL elementwise_add example (cute/ampere/kernel/elementwise/elementwise_add.py at
b2f249acd), scans them in registers, scans the thread totals up its warp by shuffles, and publishes one total per
warp in shared memory: the warp-scans form of CUB's BlockScan (cub/block/specializations/block_scan_warp_scans.cuh)
over ITEMS items per thread. One barrier per chunk suffices, since the warp totals alternate between two shared
arrays; every thread then adds the totals of the warps before its own and the carry of the earlier chunks. The block
is as wide as the row needs, from one warp up to 256 threads, so a short row keeps its lanes busy. A row whose length
is not a multiple of four takes the 32-bit atom. Each shape is compiled once with TVM-FFI, so a call passes torch
tensors straight to the launch on torch's current stream; row offsets are 64-bit."""

from functools import cache

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from kbench import setup

WARP = 32
ITEMS = 8


@cute.jit
def warp_scan(value: cutlass.Float32, lane: cutlass.Int32) -> cutlass.Float32:
    """The inclusive prefix sum up the lanes of a warp, in five shuffle steps."""
    for offset in [1, 2, 4, 8, 16]:
        below = cute.arch.shuffle_sync_up(value, offset)
        if lane >= offset:
            value = value + below
    return value


@cute.kernel
def cumsum_kernel(x: cute.Tensor, y: cute.Tensor, tiled: cute.TiledCopy, threads: cutlass.Constexpr):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % WARP
    warp = tid // WARP
    warps = threads // WARP
    length = x.shape[1]
    tile = threads * ITEMS
    gx = cute.zipped_divide(x[row, None], (tile,))
    gy = cute.zipped_divide(y[row, None], (tile,))
    thread = tiled.get_slice(tid)
    totals = cutlass.Array(cutlass.Float32, 2 * warps, space=cutlass.AddressSpace.smem)
    carry = cutlass.Float32(0.0)
    for t in cutlass.range(cute.size(gx, mode=[1])):
        start = t * tile + tid * ITEMS
        src = thread.partition_S(gx[None, t])
        dst = thread.partition_D(gy[None, t])
        values = cute.make_fragment_like(src)
        if start + ITEMS <= length:
            cute.copy(tiled, src, values)
        else:
            for i in cutlass.range_constexpr(ITEMS):
                values[i] = cutlass.Float32(0.0)
                if start + i < length:
                    values[i] = src[i]
        for i in cutlass.range_constexpr(1, ITEMS):
            values[i] = values[i] + values[i - 1]
        inclusive = warp_scan(values[ITEMS - 1], lane)
        half = (t % 2) * warps
        if lane == WARP - 1:
            totals[half + warp] = inclusive
        cute.arch.barrier()
        before = carry + inclusive - values[ITEMS - 1]
        for w in cutlass.range_constexpr(warps):
            total = totals[half + w]
            if w < warp:
                before = before + total
            carry = carry + total
        for i in cutlass.range_constexpr(ITEMS):
            values[i] = values[i] + before
        if start + ITEMS <= length:
            cute.copy(tiled, values, dst)
        else:
            for i in cutlass.range_constexpr(ITEMS):
                if start + i < length:
                    dst[i] = values[i]


@cute.jit
def launch_cumsum(x: cute.Tensor, y: cute.Tensor, stream, threads: cutlass.Constexpr, width: cutlass.Constexpr):
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), x.element_type, num_bits_per_copy=32 * width)
    tiled = cute.make_tiled_copy_tv(atom, cute.make_layout(threads), cute.make_layout(ITEMS))
    cumsum_kernel(x, y, tiled, threads).launch(grid=(x.shape[0], 1, 1), block=(threads, 1, 1), stream=stream)


@cache
def compiled(threads: int, width: int):
    shape = (cute.sym_int32(), cute.sym_int32(divisibility=width))
    rows = make_fake_compact_tensor(cutlass.Float32, shape, stride_order=(1, 0), assumed_align=4 * width)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(launch_cumsum, rows, rows, stream, threads, width, options="--enable-tvm-ffi")


def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    threads = min(256, max(WARP, 1 << (-(-x.shape[1] // ITEMS) - 1).bit_length()))
    compiled(threads, 4 if x.shape[1] % 4 == 0 else 1)(x, y)
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: CuTe DSL needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(cumsum_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
