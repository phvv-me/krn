"""KernelBench level 1, problem 88 in CuTe DSL: MinGPT's tanh GELU on the flat float32 tensor, one thread
per element. The elementwise kernel of the CuTe DSL examples with its bounds predicate, and cute.math.tanh
at full precision."""

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import from_dlpack
from kbench import setup

THREADS = 256


@cute.kernel
def gelu_kernel(x: cute.Tensor, y: cute.Tensor, n: cutlass.Int32):
    bid, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    i = bid * THREADS + tid
    if i < n:
        v = x[i]
        y[i] = 0.5 * v * (1.0 + cute.math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))


@cute.jit
def launch_gelu(x: cute.Tensor, y: cute.Tensor, n: cutlass.Int32):
    gelu_kernel(x, y, n).launch(grid=((n + THREADS - 1) // THREADS, 1, 1), block=(THREADS, 1, 1))


def tanh_gelu(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    launch_gelu(from_dlpack(x.view(-1)), from_dlpack(y.view(-1)), x.numel())
    torch.cuda.synchronize()
    return y


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: CuTe DSL needs a CUDA device here")
    (x,) = data.inputs
    data.check(bench(tanh_gelu)(torch.as_tensor(x, device="cuda")).cpu().numpy())
