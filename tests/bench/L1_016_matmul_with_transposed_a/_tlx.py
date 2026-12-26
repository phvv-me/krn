"""KernelBench level 1, problem 16 in TLX: C = A.T @ B with A stored as (K, M) and B as (K, N): the shared
warp-specialized product, which loads A as it is stored and turns it for the product."""

from functools import partial

import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy
from tlx_matmul_kernel import product


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: triton needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    data.check(to_numpy(bench(partial(product, flipped=True))(a, b)))
