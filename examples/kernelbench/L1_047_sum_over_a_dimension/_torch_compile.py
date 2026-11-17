"""KernelBench level 1, problem 47 under torch.compile: the eager `torch.sum` over dimension 1 with keepdim, compiled
once per size class with mode max-autotune-no-cudagraphs and dynamic=False. CUDA graphs are off, so launches pay
their host cost as in the other versions. The body's first call compiles outside the timed call; the protocol's
warmup then times the graph."""

import pytest
import torch
from kbench import setup


def sum_over_dim1(x: torch.Tensor) -> torch.Tensor:
    return torch.sum(x, dim=1, keepdim=True)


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
    compiled = torch.compile(sum_over_dim1, mode="max-autotune-no-cudagraphs", dynamic=False)
    (x,) = data.inputs
    data.check(bench(compiled)(torch.as_tensor(x, device=name)).cpu().numpy())
