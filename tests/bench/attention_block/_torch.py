import torch.nn.functional as F
from kbench import setup
from kbench.tensors import hold, to_numpy

from tests.bench.attention_block.common import HEAD_WIDTH


@setup
def check(data, bench, device):
    target = "cpu"
    if device.kind == "gpu":
        target = "mps" if device.target.vendor == "apple" else f"cuda:{device.ordinal or 0}"
    x, weights, out = (hold(a, target) for a in data.inputs)
    tokens, hidden = x.shape
    weights = weights.reshape(hidden, 3 * hidden)
    causal = data.params["causal"]

    def run():
        projected = (x @ weights).reshape(tokens, 3, hidden // HEAD_WIDTH, HEAD_WIDTH)
        q, k, v = projected.permute(1, 2, 0, 3).unbind()
        attended = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=causal)
        return attended.transpose(1, 2).reshape(tokens, hidden) @ out

    data.check(to_numpy(bench(run)()))
