"""KernelBench level 1, the products of a matrix in nvmath-python: `Matmul` (cuBLASLt) on float32 CUDA tensors, the
reference a matrix product is matched against on an NVIDIA card. The compute type is COMPUTE_32F, so the product is
exact float32 with no TF32, and C is the inplace output with beta 0. A with leading axes multiplies as the one matrix
its rows make, a vector B as a column, a batch of both as cuBLASLt's own batch; a triangle is kept from the product
afterwards. The plan is made before the timed call, which times `execute` alone. A matrix times a scalar or a
diagonal is no matrix product, and is left to the other languages."""

import pytest
import torch
from kbench import setup
from nvmath.linalg.advanced import Matmul, MatmulComputeType, MatmulOptions

OPTIONS = MatmulOptions(compute_type=MatmulComputeType.COMPUTE_32F, inplace=True)
TRIANGLES = {"upper": torch.triu, "lower": torch.tril}


def planned(a: torch.Tensor, b: torch.Tensor) -> Matmul:
    """The planned product of `a` and `b`, written into a tensor it holds. Not a context manager: the plugin times the
    call after the body, so the object must outlive it."""
    out = torch.empty((*a.shape[:-1], b.shape[-1]), device="cuda", dtype=torch.float32)
    product = Matmul(a, b, out, beta=0.0, options=OPTIONS)
    product.plan()
    return product


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: nvmath needs a CUDA device here")
    if data.params.get("scalar") or data.params.get("diagonal"):
        pytest.skip("unsupported: a matrix times a scalar or a diagonal is no matrix product")
    a, b = (torch.as_tensor(t, device="cuda") for t in data.inputs)
    shape = (*a.shape[:-1], b.shape[-1]) if b.ndim > 1 else (a.shape[0], 1)
    if b.ndim == 1:
        b = b.unsqueeze(1)
    if a.ndim > 2 and b.ndim == 2:
        a = a.reshape(-1, a.shape[-1])
    result = bench(planned(a, b).execute)().reshape(shape)
    triangle = data.params.get("triangle")
    data.check((TRIANGLES[triangle](result) if triangle else result).cpu().numpy())
