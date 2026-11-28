"""Feature folder F9 (fp4 pairs) in MLX: the two E2M1 codes of each byte, low nibble first, decoded by lookup in the
table of the 16 E2M1 values (code 8 is -0.0), since MLX has no fp4 type."""

import mlx.core as mx
import numpy as np
from kbench import setup

E2M1 = mx.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def decode_pairs(codes: mx.array) -> mx.array:
    out = mx.stack([mx.take(E2M1, codes & 15), mx.take(E2M1, codes >> 4)], axis=1)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(decode_pairs)(mx.array(codes.astype(np.int32)))))
