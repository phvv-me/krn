"""KernelBench level 1, problem 16 in nvmath-python: C = A.T @ B through `Matmul` (cuBLASLt) on float32 CUDA tensors.
A is passed as the torch `.T` view, a strided operand that cuBLASLt reads in place with no copy. The compute type is
COMPUTE_32F, so the product is exact float32 with no TF32, and C is the inplace output with beta 0. The plan is made
before the timed call, which times `execute` alone."""

import pytest
import torch
from kbench import setup
from nvmath.linalg.advanced import Matmul, MatmulComputeType, MatmulOptions

OPTIONS = MatmulOptions(compute_type=MatmulComputeType.COMPUTE_32F, inplace=True)


def plan(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> Matmul:
    """The planned product of a and b, written into c. Not a context manager: the plugin times the call after the body,
    so the object must outlive it."""
    mm = Matmul(a, b, c, beta=0.0, options=OPTIONS)
    mm.plan()
    return mm


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: nvmath needs a CUDA device here")
    a, b = (torch.as_tensor(t, device="cuda") for t in data.inputs)
    c = torch.empty((a.shape[1], b.shape[1]), device="cuda", dtype=torch.float32)
    mm = plan(a.T, b, c)
    data.check(bench(mm.execute)().cpu().numpy())
