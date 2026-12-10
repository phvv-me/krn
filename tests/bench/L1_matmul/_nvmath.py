import pytest
import torch
from kbench import setup
from kbench.tensors import hold
from nvmath.linalg.advanced import Matmul

from tests.bench.common.py.nvmath_product import planned
from tests.bench.L1_matmul.common import matrix_shapes

TRIANGLES = {"upper": torch.Tensor.triu_, "lower": torch.Tensor.tril_}


def triangular(plan: Matmul, side: str) -> torch.Tensor:
    return TRIANGLES[side](plan.execute())


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: nvmath needs a CUDA device here")
    if len(data.inputs) != 2 or data.params.get("diagonal"):
        pytest.skip("unsupported: a matrix times a scalar or a diagonal is no matrix product")
    left, right = (hold(t, "cuda") for t in data.inputs)
    if right.ndim == 3:
        shape = (*left.shape[:-1], right.shape[-1])
    else:
        left_shape, right_shape, shape = matrix_shapes(left.shape, right.shape)
        left, right = left.reshape(left_shape), right.reshape(right_shape)
    plan = planned(left, right, torch.float32)
    side = data.params.get("triangle")
    result = bench(triangular)(plan, side) if side else bench(plan.execute)()
    data.check(result.reshape(shape).cpu().numpy())
