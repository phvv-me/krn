"""NVFP4 GEMV through nvmath's cuBLASLt block-scaled product: every batch in one planned call, the vector padded to the
128 columns cuBLASLt's NVFP4 mode asks for (it refuses one), E4M3 scales in its blocked layout, float16 out written in
place; the first column of each product is the GEMV. The timed call executes the plan."""

import pytest
import torch
from kbench import setup
from kbench.tensors import to_numpy
from nvmath.linalg.advanced import Matmul, MatmulOptions

from tests.bench.B1_nvfp4_gemv.held import held


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: nvmath's NVFP4 product needs a CUDA device")
    a, b, sa, sb = held(data.inputs, rows=128)
    out = torch.empty((*a.shape[:2], 128), dtype=torch.float16, device="cuda")
    scales = {"a": sa.flatten(), "b": sb.flatten()}
    product = Matmul(
        a, b.mT, out, beta=0.0, quantization_scales=scales, options=MatmulOptions(block_scaling=True, inplace=True)
    )
    product.plan()
    bench(product.execute)()
    data.check(to_numpy(out[..., 0]))
