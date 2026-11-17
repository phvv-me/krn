"""KernelBench level 1, problem 23 in CuTe DSL: the softmax of each row of 393216 columns, one block per row.
Each thread folds its strided columns into a running (max, scaled sum); a warp, then the block, merges the states.
Every thread then writes its normalized columns. The optimized softmax of the CuTe DSL notebooks, with dynamic
loops for long rows and the exponential at full precision."""

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import from_dlpack
from kbench import setup

THREADS = 256
WARP = 32
WARPS = THREADS // WARP


def merge(peak, total, other_peak, other_total):
    """The (max, sum of exp(x - max)) state of two sets of values, rescaled onto their common maximum."""
    new_peak = cute.math.max(peak, other_peak)
    return new_peak, total * cute.math.exp(peak - new_peak) + other_total * cute.math.exp(other_peak - new_peak)


@cute.kernel
def softmax_kernel(x: cute.Tensor, y: cute.Tensor, cols: cutlass.Int32):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    base = row * cols
    peaks = cutlass.Array(cutlass.Float32, WARPS, space=cutlass.AddressSpace.smem)
    totals = cutlass.Array(cutlass.Float32, WARPS, space=cutlass.AddressSpace.smem)
    peak = cutlass.Float32(-3.4028235e38)
    total = cutlass.Float32(0.0)
    for i in range(0, cols, THREADS):
        c = i + tid
        if c < cols:
            peak, total = merge(peak, total, x[base + c], cutlass.Float32(1.0))
    for offset in [16, 8, 4, 2, 1]:
        peak, total = merge(
            peak, total, cute.arch.shuffle_sync_down(peak, offset), cute.arch.shuffle_sync_down(total, offset)
        )
    if tid % WARP == 0:
        peaks[tid // WARP] = peak
        totals[tid // WARP] = total
    cute.arch.barrier()
    if tid == 0:
        for w in cutlass.range_constexpr(1, WARPS):
            peaks[0], totals[0] = merge(peaks[0], totals[0], peaks[w], totals[w])
    cute.arch.barrier()
    row_peak = peaks[0]
    row_total = totals[0]
    for i in range(0, cols, THREADS):
        c = i + tid
        if c < cols:
            y[base + c] = cute.math.exp(x[base + c] - row_peak) / row_total


@cute.jit
def launch_softmax(x: cute.Tensor, y: cute.Tensor, rows: cutlass.Int32, cols: cutlass.Int32):
    softmax_kernel(x, y, cols).launch(grid=(rows, 1, 1), block=(THREADS, 1, 1))


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    launch_softmax(from_dlpack(x.view(-1)), from_dlpack(y.view(-1)), x.shape[0], x.shape[1])
    torch.cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: CuTe DSL needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
