"""KernelBench level 1, the activations in Helion: each function as its torch call.

The flat elementwise form of Helion's examples/add.py (revision v1.6.0): one hl.tile over the input viewed flat in
512-element tiles with 8 warps, the ragged last tile masked by the compiler, FMA contraction off, float32 math at
every type.
The tile, 512 elements with 8 warps, is the fastest at the timed size of a sweep of 512 to 16384 elements and 4 or 8
warps on the RTX 5080 (E1_exp at kb and L1_019 at mid; Helion 1.6.0, 2026-11-24), a tie within 1% going to the smaller
block, which wastes fewer lanes on short inputs."""

from collections.abc import Callable
from functools import partial

import helion
import helion.language as hl
import pytest
import torch
import torch.nn.functional as F
from helion.autotuner.config_fragment import BooleanFragment
from kbench import setup
from kbench.plugin import NamedRefusal
from kbench.tensors import best_device, hold, to_numpy
from triton.compiler.errors import CompilationError

FUNCTIONS = {
    "relu": torch.relu,
    "leaky_relu": lambda v: F.leaky_relu(v, negative_slope=0.01),
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "swish": lambda v: v * torch.sigmoid(v),
    "selu": torch.selu,
    "hard_sigmoid": F.hardsigmoid,
    "softplus": lambda v: F.softplus(v, beta=1.0, threshold=20.0),
    "softsign": lambda v: v / (1.0 + v.abs()),
    "elu": lambda v: F.elu(v, alpha=1.0),
    "hardtanh": lambda v: F.hardtanh(v, min_val=-1.0, max_val=1.0),
    "gelu": lambda v: 0.5 * v * (1.0 + torch.erf(v * 0.7071067811865476)),
    "new_gelu": lambda v: 0.5 * v * (1.0 + torch.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))),
}


@helion.kernel(config=helion.Config(block_sizes=[512], num_warps=8, _triton_config_enable_fp_fusion=False))
def activation_kernel(x: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    hl.register_tunable("_triton_config_enable_fp_fusion", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = fn(x[tile].to(torch.float32)).to(x.dtype)
    return out


def activation(function: str, x: torch.Tensor) -> torch.Tensor:
    return activation_kernel(x.view(-1), FUNCTIONS[function]).view(x.shape)


@setup
def check(data, bench):
    if best_device() != "cuda":
        pytest.skip("unsupported: helion needs a CUDA device here")
    (x,) = data.inputs
    with NamedRefusal.triton_fp8(CompilationError):
        y = bench(partial(activation, data.params["function"]))(hold(x, "cuda"))
    data.check(to_numpy(y))
