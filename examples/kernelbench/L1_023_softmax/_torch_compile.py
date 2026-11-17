"""KernelBench level 1, problem 23 under torch.compile: the eager `F.softmax` over dimension 1, compiled once per size
class with mode max-autotune-no-cudagraphs and dynamic=False. CUDA graphs are off, so launches pay their host cost
as in the other versions. The body's first call compiles outside the timed call; the protocol's warmup then times
the compiled graph."""

import pytest
import torch
import torch.nn.functional as F
from kbench import setup


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    return F.softmax(x, dim=1)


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
    compiled = torch.compile(softmax_rows, mode="max-autotune-no-cudagraphs", dynamic=False)
    (x,) = data.inputs
    data.check(bench(compiled)(torch.as_tensor(x, device=name)).cpu().numpy())
