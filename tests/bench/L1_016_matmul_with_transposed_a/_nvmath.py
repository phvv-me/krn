"""cuBLASLt reads A.T as a strided view, accumulates in FP32 and writes the product in the input dtype."""

import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.common.py.nvmath_product import planned


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: nvmath needs a CUDA device here")
    a, b = (hold(t, "cuda") for t in data.inputs)
    mm = planned(a.T, b, a.dtype)
    data.check(to_numpy(bench(mm.execute)()))
