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


def planned(left: torch.Tensor, right: torch.Tensor) -> Matmul:
    """The planned float32 product of `left` (..., m, k) and `right` (..., k, n), written into a (..., m, n) tensor.

    The object holds that tensor. It is not a context manager: the plugin times the call after the body, so the object
    must outlive it."""
    out = torch.empty((*left.shape[:-1], right.shape[-1]), device="cuda", dtype=torch.float32)
    product = Matmul(left, right, out, beta=0.0, options=OPTIONS)
    product.plan()
    return product


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: nvmath needs a CUDA device here")
    if data.params.get("scalar") or data.params.get("diagonal"):
        pytest.skip("unsupported: a matrix times a scalar or a diagonal is no matrix product")
    left, right = (torch.as_tensor(t, device="cuda") for t in data.inputs)
    shape = (*left.shape[:-1], right.shape[-1]) if right.ndim > 1 else (left.shape[0], 1)
    if right.ndim == 1:
        right = right.unsqueeze(1)
    if left.ndim > 2 and right.ndim == 2:
        left = left.reshape(-1, left.shape[-1])
    result = bench(planned(left, right).execute)().reshape(shape)
    triangle = data.params.get("triangle")
    data.check((TRIANGLES[triangle](result) if triangle else result).cpu().numpy())
