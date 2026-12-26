"""FlashAttention's forward in TLX. The prefill of halves is the shared warp-specialized attention, whose scores and
sums stay in tensor memory. FP32 and calls of one tile of queries or fewer take this folder's Triton version."""

import pytest
import torch
from kbench import setup
from tlx_attention_kernel import ROWS, prefill
from tlx_matmul_kernel import fits_tensor_memory

from tests.bench.common.py.torch_attention import checked, tensors

from . import _triton


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The attention of `q` (batch, heads, queries, width) over `k` and `v` (batch, heads, keys, width).

    The result has the shape and the dtype of `q`."""
    rows = (tensor.flatten(0, 2) for tensor in (q, k, v))
    return (prefill if q.shape[2] > ROWS and fits_tensor_memory(*rows) else _triton.attention)(q, k, v)


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    checked(data, bench(attention)(*tensors(data)))
