"""KernelBench level 1, problem 89 in CuTe DSL: the cumulative sum of each row of 32768 values.
One block per row walks it in THREADS-wide chunks: a warp scan by shuffles, the warp totals scanned through
shared memory, and the carry of earlier chunks added in. The prefix sum of the CuTe DSL notebooks, carried
across chunks."""

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import from_dlpack
from kbench import setup

THREADS = 256
WARP = 32
WARPS = THREADS // WARP


@cute.jit
def warp_scan(value, lane):
    """The inclusive prefix sum up the lanes of a warp, in five shuffle steps."""
    for offset in [1, 2, 4, 8, 16]:
        below = cute.arch.shuffle_sync_up(value, offset)
        if lane >= offset:
            value = value + below
    return value


@cute.kernel
def cumsum_kernel(x: cute.Tensor, y: cute.Tensor, length: cutlass.Int32):
    row, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % WARP
    warp = tid // WARP
    base = row * length
    totals = cutlass.Array(cutlass.Float32, WARPS, space=cutlass.AddressSpace.smem)
    carry = cutlass.Float32(0.0)
    for i in range(0, length, THREADS):
        c = i + tid
        value = cutlass.Float32(0.0)
        if c < length:
            value = x[base + c]
        value = warp_scan(value, lane)
        if lane == WARP - 1:
            totals[warp] = value
        cute.arch.barrier()
        if warp == 0:
            total = cutlass.Float32(0.0)
            if lane < WARPS:
                total = totals[lane]
            total = warp_scan(total, lane)
            if lane < WARPS:
                totals[lane] = total
        cute.arch.barrier()
        if warp > 0:
            value = value + totals[warp - 1]
        value = value + carry
        if c < length:
            y[base + c] = value
        carry = carry + totals[WARPS - 1]
        cute.arch.barrier()


@cute.jit
def launch_cumsum(x: cute.Tensor, y: cute.Tensor, rows: cutlass.Int32, length: cutlass.Int32):
    cumsum_kernel(x, y, length).launch(grid=(rows, 1, 1), block=(THREADS, 1, 1))


def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    launch_cumsum(from_dlpack(x.view(-1)), from_dlpack(y.view(-1)), x.shape[0], x.shape[1])
    torch.cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: CuTe DSL needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(cumsum_rows)(torch.as_tensor(x, device="cuda")).cpu().numpy())
