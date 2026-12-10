"""NVFP4 GEMV in eager PyTorch, GPU MODE's own reference: one `torch._scaled_mm` a batch, the matrix times the vector
padded to 16 rows (torch refuses a dimension of the second operand that 16 does not divide), E4M3 scales in cuBLAS's
blocked layout, float16 out; the first column of each product is the GEMV."""

import pytest
import torch
from kbench import setup
from kbench.tensors import to_numpy

from tests.bench.B1_nvfp4_gemv.held import held


def gemv(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            torch._scaled_mm(a[i], b[i].t(), sa[i].flatten(), sb[i].flatten(), out_dtype=torch.float16)[:, 0]
            for i in range(len(a))
        ]
    )


@setup
def check(data, bench):
    if not torch.cuda.is_available():
        pytest.skip("unsupported: torch's NVFP4 product needs a CUDA device")
    data.check(to_numpy(bench(gemv)(*held(data.inputs, rows=16))))
