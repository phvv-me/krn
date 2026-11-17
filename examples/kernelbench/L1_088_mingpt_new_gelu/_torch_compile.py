"""KernelBench level 1, problem 88 under torch.compile: MinGPT's tanh GELU as the eager version writes it, compiled
once per size class with mode max-autotune-no-cudagraphs and dynamic=False. CUDA graphs are off, so launches pay
their host cost as in the other versions. The body's first call compiles outside the timed call; the protocol's
warmup then times the graph."""

import math

import pytest
import torch
from kbench import setup


def new_gelu(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def _best_device() -> str | None:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return None


@setup
def check(data, bench):
    if (name := _best_device()) is None:
        pytest.skip("unsupported: torch has neither a CUDA nor an MPS device here")
    torch.backends.cuda.matmul.allow_tf32 = False
    compiled = torch.compile(new_gelu, mode="max-autotune-no-cudagraphs", dynamic=False)
    (x,) = data.inputs
    data.check(bench(compiled)(torch.as_tensor(x, device=name)).cpu().numpy())
