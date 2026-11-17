"""KernelBench level 1, problem 47 in CuTe DSL: the sum over dimension 1 kept as an axis of length one.
One thread per output element walks the reduced axis in order, so the threads of a warp read neighbouring
columns together. The naive GEMM of the CuTe DSL notebooks, with its serial reduction over the reduced axis."""

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import from_dlpack
from kbench import setup

THREADS = 256


@cute.kernel
def sum_kernel(x: cute.Tensor, y: cute.Tensor, dim1: cutlass.Int32, dim2: cutlass.Int32, outputs: cutlass.Int32):
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    i = bid * THREADS + tid
    if i < outputs:
        b = i // dim2
        j = i % dim2
        acc = cutlass.Float32(0.0)
        for k in range(dim1):
            acc = acc + x[(b * dim1 + k) * dim2 + j]
        y[i] = acc


@cute.jit
def launch_sum(x: cute.Tensor, y: cute.Tensor, dim1: cutlass.Int32, dim2: cutlass.Int32, outputs: cutlass.Int32):
    sum_kernel(x, y, dim1, dim2, outputs).launch(grid=((outputs + THREADS - 1) // THREADS, 1, 1), block=(THREADS, 1, 1))


def sum_over_dim1(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty(x.shape[0], 1, x.shape[2], dtype=x.dtype, device=x.device)
    launch_sum(from_dlpack(x.view(-1)), from_dlpack(y.view(-1)), x.shape[1], x.shape[2], x.shape[0] * x.shape[2])
    torch.cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: CuTe DSL needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(sum_over_dim1)(torch.as_tensor(x, device="cuda")).cpu().numpy())
