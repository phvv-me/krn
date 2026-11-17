"""KernelBench level 1, problem 16 under torch.compile: the eager `torch.matmul` of the transposed A with B, compiled
once per size class with mode max-autotune-no-cudagraphs (Inductor's Triton GEMM templates and cuBLAS, chosen per
shape) and dynamic=False. CUDA graphs are off, so launches pay their host cost as in the other versions. The body's
first call compiles and autotunes outside the timed call; the protocol's warmup then times the compiled graph. TF32
is off."""

import pytest
import torch
from kbench import setup


def matmul_at_b(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(a.T, b)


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
    compiled = torch.compile(matmul_at_b, mode="max-autotune-no-cudagraphs", dynamic=False)
    a, b = (torch.as_tensor(t, device=name) for t in data.inputs)
    data.check(bench(compiled)(a, b).cpu().numpy())
