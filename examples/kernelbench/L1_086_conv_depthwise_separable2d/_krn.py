"""KernelBench level 1, problem 86 in krn: the depthwise stage and then the pointwise stage, both run by one grouped
two-dimensional kernel. Each item sums the products of its window over the input channels of its group and the kernel
taps in loops, and the stride, padding, dilation and groups are kernel arguments. The depthwise stage has one group per
channel and writes an intermediate tensor, which the pointwise stage reads with one group.
"""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

PADDING = 1


@kernel
def conv2d(
    x: Tensor[T.f32, T.L[4]],
    w: Tensor[T.f32, T.L[4]],
    y: Tensor[T.f32, T.L[4]],
    stride_h: T.i64,
    stride_w: T.i64,
    padding_h: T.i64,
    padding_w: T.i64,
    dilation_h: T.i64,
    dilation_w: T.i64,
    groups: T.i64,
) -> None:
    for n, oc, r, c in items(y.shape[0], y.shape[1], y.shape[2], y.shape[3]):
        first = oc // (y.shape[1] // groups) * w.shape[1]
        acc = T.f32(0)
        for ic in range(w.shape[1]):
            for u in range(w.shape[2]):
                for v in range(w.shape[3]):
                    i = r * stride_h - padding_h + u * dilation_h
                    j = c * stride_w - padding_w + v * dilation_w
                    if i >= 0 and i < x.shape[2] and j >= 0 and j < x.shape[3]:
                        acc = acc + x[n, first + ic, i, j] * w[oc, ic, u, v]
        y[n, oc, r, c] = acc


@setup
def check(data, bench, device):
    x, depthwise, pointwise = data.inputs
    batch, channels, height, width = x.shape
    mid = krn.empty((batch, channels, height, width), dtype=T.f32, device=device)
    y = krn.empty((batch, pointwise.shape[0], height, width), dtype=T.f32, device=device)
    conv2d[device](
        krn.tensor(np.ascontiguousarray(x), device=device),
        krn.tensor(np.ascontiguousarray(depthwise), device=device),
        mid,
        *(T.i64(v) for v in (1, 1, PADDING, PADDING, 1, 1)),
        T.i64(channels),
    )
    bench(conv2d)(
        mid,
        krn.tensor(np.ascontiguousarray(pointwise), device=device),
        y,
        *(T.i64(v) for v in (1, 1, 0, 0, 1, 1)),
        T.i64(1),
    )
    data.check(y.numpy())
