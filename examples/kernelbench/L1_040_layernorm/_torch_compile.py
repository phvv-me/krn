"""KernelBench level 1, problem 40 under torch.compile: the eager `F.layer_norm` over the three trailing axes, eps at
torch's 1e-5 default, compiled once per size class with mode max-autotune-no-cudagraphs and dynamic=False. CUDA
graphs are off, so launches pay their host cost as in the other versions. The body's first call compiles outside
the timed call."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, x.shape[1:])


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
    compiled = torch.compile(layer_norm, mode="max-autotune-no-cudagraphs", dynamic=False)
    (x,) = data.inputs
    data.check(bench(compiled)(torch.as_tensor(x, device=name)).cpu().numpy())
