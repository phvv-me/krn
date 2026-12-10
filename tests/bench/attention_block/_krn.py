import numpy as np
from kbench import setup

import krn
from krn import items, kernel, lib
from krn.lib.candidates import Declined
from tests.bench.attention_block.common import HEAD_WIDTH
from tests.bench.common.py.block_operands import measure, place_inputs


@kernel
def split_heads(projected, q, k, v):
    for head, token, lane in items(q.shape[1], q.shape[2], q.shape[3]):
        feature = head * q.shape[3] + lane
        hidden = q.shape[1] * q.shape[3]
        q[0, head, token, lane] = projected[token, feature]
        k[0, head, token, lane] = projected[token, hidden + feature]
        v[0, head, token, lane] = projected[token, 2 * hidden + feature]


@kernel
def join_heads(attended, joined):
    for token, feature in items(joined):
        joined[token, feature] = attended[0, feature // attended.shape[3], token, feature % attended.shape[3]]


def portable(data, bench, device):
    (x, weights, out), unpack = place_inputs(data, device)
    tokens, hidden = x.shape
    for decode in unpack:
        decode()
    project = lib.plan_matmul(x, weights.reshape(hidden, 3 * hidden))
    heads = (1, hidden // HEAD_WIDTH, tokens, HEAD_WIDTH)
    q, k, v = (krn.empty(heads, dtype=x.dtype, device=device) for _ in range(3))
    joined = krn.zeros((tokens, hidden), dtype=x.dtype, device=device)  # A plan may try the projection during setup.
    output = lib.plan_matmul(joined, out)
    causal = data.params["causal"]

    def run():
        split_heads(project(), q, k, v)
        attended = lib.attention(q, k, v, causal=causal)
        join_heads(attended, joined)
        return output()

    data.check(measure(bench, unpack, run).numpy())


@setup
def check(data, bench, device):
    x = data.inputs[0]
    if device.target.arch == "apple_m4" and x.dtype == np.float16:
        try:
            from tests.bench.attention_block.cooperative import prepare

            run = prepare(data, device)
        except ModuleNotFoundError as error:
            if error.name not in ("mlx", "mlx.core"):
                raise
        except Declined:
            pass
        else:
            data.check(np.asarray(bench(run)()))
            return
    portable(data, bench, device)
