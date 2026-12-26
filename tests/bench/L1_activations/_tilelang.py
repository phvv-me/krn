"""The two GELUs in float32 with TileLang, on the flat tensor: blocks of THREADS lanes each own BLOCK
contiguous values, a T.Parallel loop that the lowering vectorizes into 128-bit loads and stores and guards past the
end itself, so any length needs no check in the kernel. The flat grid lies on gridDim.x alone, so no axis meets the
65535 cap of gridDim.y. The elementwise pattern of the upstream examples
(examples/elementwise/example_elementwise_add.py at 348e807). The kernel is built once per length and function and
called directly; Metal is synchronized after the call."""

from functools import partial

import pytest
import tilelang
import tilelang.language as T
import torch
from kbench import setup

THREADS = 256
BLOCK = 1024
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"


@tilelang.jit
def gelu_kernel(n: int, exact: bool):
    @T.prim_func
    def main(a_x: T.Tensor((n,), T.float32), b_y: T.Tensor((n,), T.float32)):
        with T.Kernel(T.ceildiv(n, BLOCK), threads=THREADS) as bx:
            for i in T.Parallel(BLOCK):
                v = a_x[bx * BLOCK + i]
                if exact:
                    b_y[bx * BLOCK + i] = 0.5 * v * (1.0 + T.erf(v * 0.7071067811865476))
                else:
                    b_y[bx * BLOCK + i] = 0.5 * v * (1.0 + T.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))

    return main


def activation(function: str, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    gelu_kernel(x.numel(), function == "gelu")(x.view(-1), out.view(-1))
    if DEVICE == "mps":
        torch.mps.synchronize()
    return out


@setup
def check(data, bench):
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("unsupported: tilelang needs an MPS or CUDA device here")
    (x,) = data.inputs
    data.check(bench(partial(activation, data.params["function"]))(torch.as_tensor(x, device=DEVICE)).cpu().numpy())
