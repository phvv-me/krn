import mlx.core as mx
import numpy as np
from kbench import setup
from kbench.plugin import NamedRefusal

from tests.bench.attention_block.metal import finish


@setup
def check(data, bench, device):
    if device.target.arch != "apple_m4":
        raise NamedRefusal("the comparison requires the M4 GPU")
    with mx.stream(mx.gpu):
        x, qkv, out = (mx.array(a.astype(np.float32)).astype(getattr(mx, a.dtype.name)) for a in data.inputs)
        qkv = qkv.reshape(x.shape[1], -1)
        mx.eval(x, qkv, out)

        def run():
            with mx.stream(mx.gpu):
                return finish(x @ qkv, out, **data.params)

        result = bench(run)()
    data.check(np.asarray(result.astype(mx.float32)))
