"""The attention block in TLX: the shared product projects queries, keys and values at once, the shared attention mixes
the tokens of each head, and the product again projects the output. Halves only: the FP32 kernels Meta publishes have no
causal form and no tensor cores at IEEE precision."""

import pytest
import torch
from kbench import setup
from kbench.tensors import hold, to_numpy
from tlx_attention_kernel import prefill
from tlx_matmul_kernel import fits_tensor_memory, product

from tests.bench.attention_block.common import HEAD_WIDTH


@setup
@pytest.mark.usefixtures("cuda_device")
def check(data, bench):
    x, weights, out = (hold(a, "cuda") for a in data.inputs)
    tokens, hidden = x.shape
    weights = weights.reshape(hidden, 3 * hidden)
    if not fits_tensor_memory(x, weights, out):
        pytest.skip(
            "unsupported: the TLX attention keeps the sums of halves in tensor memory, which this card or type lacks"
        )

    def run() -> torch.Tensor:
        """The mixed tokens, of the shape (tokens, hidden) and the dtype of `x`."""
        projected = product(x, weights).reshape(tokens, 3, hidden // HEAD_WIDTH, HEAD_WIDTH)
        q, k, v = projected.permute(1, 2, 0, 3).contiguous().unbind()
        attended = prefill(q[None], k[None], v[None], causal=data.params["causal"])
        return product(attended[0].transpose(0, 1).reshape(tokens, hidden), out)

    data.check(to_numpy(bench(run)()))
