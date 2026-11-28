"""Feature folder U1 in MLX: each two-byte row checked as UTF-8, with array tests standing in for a string decoder: a
row is valid when both bytes are ASCII (two code points) or a lead byte C2 to DF meets a continuation byte 80 to BF
(one). Otherwise the first invalid byte is the second when the first is ASCII, else the first."""

import mlx.core as mx
import numpy as np
from kbench import setup

NONE = 0xFFFFFFFF


@mx.compile
def _utf8_rows(codes: mx.array) -> mx.array:
    first, second = codes >> 8, codes & 0xFF
    ascii_first = first < 0x80
    valid = (ascii_first & (second < 0x80)) | ((first >= 0xC2) & (first <= 0xDF) & (second >= 0x80) & (second <= 0xBF))
    bad = mx.where(valid, NONE, ascii_first.astype(mx.int64))
    count = mx.where(valid, 1 + ascii_first.astype(mx.int64), 0)
    return mx.stack([bad, valid.astype(mx.int64), count], axis=1)


def utf8_rows(codes: mx.array) -> mx.array:
    out = _utf8_rows(codes)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    data.check(np.array(bench(utf8_rows)(mx.array(codes.astype(np.int64)))).astype(np.float64))
