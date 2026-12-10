import mlx.core as mx
import numpy as np

import krn
from krn.lang.apple import mps, npu
from tests.bench.attention_block.metal import finish


def prepare(data, device):
    tokens, hidden = data.inputs[0].shape
    causal = data.params["causal"]
    # Warm M4 Pro sweeps put the crossover at 512 tokens, or 256 for wide unmasked prefill.
    split = hidden >= 2048 and (tokens >= 512 or (not causal and hidden >= 4096 and tokens >= 256))
    count = 2 if split and causal else 3
    x, weights, out = data.inputs
    x = krn.asarray(x, device=device)
    shared_weights = np.ascontiguousarray(weights[:, :count]).reshape(hidden, count * hidden)
    projected = krn.empty((tokens, count * hidden), dtype=krn.T.f16, device=device)
    stream = device.stream()
    weights_on_device = krn.tensor(shared_weights, device=device)
    if split:
        # Balance about five eighths of the total projection work against the GPU, including its causal V.
        lanes = min(min(tokens - 1, npu.EXTENT) // npu.LANE, round(15 * tokens / (8 * count * npu.LANE)))
        product = npu.prepare(x, weights_on_device, projected, rows=lanes * npu.LANE, stream=stream)
    else:
        product = mps.prepare(x, weights_on_device, projected, stream=stream)
    with mx.stream(mx.gpu):
        shared = mx.from_dlpack(projected, copy=False)
        weight = mx.array(out)
        if count == 2:
            gpu_x = mx.from_dlpack(x, copy=False)
            value_weight = mx.array(np.ascontiguousarray(weights[:, 2]))
            mx.eval(value_weight)
        mx.eval(weight)

        def run():
            with mx.stream(mx.gpu):
                value = None
                if count == 2:
                    value = gpu_x @ value_weight
                    mx.async_eval(value)
                product()
                stream.record().wait()
                return finish(shared, weight, causal=causal, value=value)

    return run
