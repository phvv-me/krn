"""KernelBench level 1, problem 1 in float64, in eager PyTorch: `torch.matmul` of two float64 square matrices on CUDA,
which cuBLAS runs as native DGEMM on the card's FP64 units. MPS has no float64, so only CUDA runs it."""

import torch
from kbench import setup
from kbench.plugin import NamedRefusal


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        raise NamedRefusal("unsupported: float64 matmul here needs a CUDA device; MPS has no float64")
    a, b = (torch.as_tensor(t, device="cuda") for t in data.inputs)
    data.check(bench(torch.matmul)(a, b).cpu().numpy())
