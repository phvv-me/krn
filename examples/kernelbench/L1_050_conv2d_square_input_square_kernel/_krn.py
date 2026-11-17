"""KernelBench level 1, problem 50 in krn: one item per output element, which sums the products of its window over every
input channel and kernel tap in loops. The stride, padding and dilation are per axis and the groups are a kernel
argument; the kernel extents come from the weights, so this kernel serves the other two-dimensional convolutions.
"""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

STRIDE, PADDING, DILATION, GROUPS = (4, 4), (2, 2), (1, 1), 1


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
    x, w = data.inputs
    out_height = (x.shape[2] + 2 * PADDING[0] - DILATION[0] * (w.shape[2] - 1) - 1) // STRIDE[0] + 1
    out_width = (x.shape[3] + 2 * PADDING[1] - DILATION[1] * (w.shape[3] - 1) - 1) // STRIDE[1] + 1
    y = krn.empty((x.shape[0], w.shape[0], out_height, out_width), dtype=T.f32, device=device)
    bench(conv2d)(
        krn.tensor(np.ascontiguousarray(x), device=device),
        krn.tensor(np.ascontiguousarray(w), device=device),
        y,
        *(T.i64(v) for v in (*STRIDE, *PADDING, *DILATION)),
        T.i64(GROUPS),
    )
    data.check(y.numpy())
