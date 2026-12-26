from kbench import setup
from packed_rows import check_output, pack, schedule

import krn

from . import common


def window_modifiers(width):
    return (
        lambda b, h, i, j: (j < 4) | (i - j < width),
        lambda score, b, h, i, j: score * 0.5 - krn.T.f32(i - j) / width,
    )


def attend(q, k, v, pattern, window):
    if not window:
        return krn.nn.attn(q, k, v, mask=pattern)
    keep, score = window_modifiers(window)
    return krn.nn.attn(q, k, v, mask=pattern, causal=True, mask_mod=keep, score_mod=score)


@setup
def check(data, bench, device):
    support, q, k, v = data.inputs
    pattern = pack(data, device, support, ordered=True)
    query, keys, values = (krn.tensor(x, device=device) for x in (q, k, v))
    window = common.charge(data)
    result = bench(attend, check_scope=schedule(data))(query, keys, values, pattern, window)
    check_output(data, result.numpy())
