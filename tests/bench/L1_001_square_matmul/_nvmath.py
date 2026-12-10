"""Square cuBLASLt product through nvmath. Float32, float16 and bfloat16 inputs use float32 accumulation.
C has the operands' dtype. The timed call executes the prepared plan and writes directly to C."""

import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.common.py.nvmath_product import planned


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: nvmath needs a CUDA device here")
    dtype = data.inputs[0].dtype.name
    if dtype not in ("float32", "float16", "bfloat16"):
        pytest.skip(f"unsupported: the nvmath reference for {dtype} requires a separate scaled-product plan")
    a, b = (hold(t, "cuda") for t in data.inputs)
    mm = planned(a, b, a.dtype)
    data.check(to_numpy(bench(mm.execute)()))
