"""Feature folder G2 in MLX: the chain 2x + 1 then its square, compiled once by `mx.compile` and replayed, MLX's form of
a recorded graph, checked bit for bit against the uncompiled chain. Then the chain on a producer stream and a copy of
its result on a consumer stream, which MLX orders by the data the copy reads. A half input is read in its own type and
the chain runs in float32, as krn's version does."""

import mlx.core as mx
import numpy as np
from kbench import setup
from kbench.mlx import hold


def chain(x: mx.array) -> mx.array:
    y = x.astype(mx.float32) * 2.0 + 1.0
    return y * y


compiled = mx.compile(chain)


def replay(x: mx.array) -> mx.array:
    out = compiled(x)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (x,) = data.inputs
    source = hold(x)
    direct = np.array(chain(source)).view(np.uint32)
    replayed = np.array(bench(replay)(source))
    np.testing.assert_array_equal(replayed.view(np.uint32), direct, err_msg="replay")
    producer, consumer = mx.new_stream(mx.gpu), mx.new_stream(mx.gpu)
    with mx.stream(producer):
        produced = chain(source)
    with mx.stream(consumer):
        copied = produced + 0.0
    np.testing.assert_array_equal(np.array(copied).view(np.uint32), direct, err_msg="stream order")
    data.check(replayed.astype(np.float64))
