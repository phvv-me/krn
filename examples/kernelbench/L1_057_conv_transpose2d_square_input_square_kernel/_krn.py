"""KernelBench level 1, problem 57 in krn: a gather over the output, one item per output element. Each output sums
the input
elements whose window covers it, for every input channel of its group and every kernel position: input index
(row + padding - u * dilation) / stride, taken only where that is whole and in range. Stride, padding, dilation and
groups
are kernel arguments, so one kernel serves the other transposed 2D convolutions.
"""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

STRIDE, PADDING, DILATION, GROUPS = 1, 0, 1, 1


@kernel
def conv_transpose2d(
    x: Tensor[T.f32, T.L[4]],
    w: Tensor[T.f32, T.L[4]],
    y: Tensor[T.f32, T.L[4]],
    stride: T.i64,
    padding: T.i64,
    dilation: T.i64,
    groups: T.i64,
) -> None:
    for n, oc, r, c in items(y.shape[0], y.shape[1], y.shape[2], y.shape[3]):
        per_group = y.shape[1] // groups
        group = oc // per_group
        local = oc - group * per_group
        in_per_group = x.shape[1] // groups
        acc = T.f32(0)
        for ic in range(in_per_group):
            channel = group * in_per_group + ic
            for u in range(w.shape[2]):
                for v in range(w.shape[3]):
                    a = r + padding - u * dilation
                    b = c + padding - v * dilation
                    if a >= 0 and b >= 0 and a % stride == 0 and b % stride == 0:
                        i = a // stride
                        j = b // stride
                        if i < x.shape[2] and j < x.shape[3]:
                            acc = acc + x[n, channel, i, j] * w[channel, local, u, v]
        y[n, oc, r, c] = acc


@setup
def check(data, bench, device):
    x, w = data.inputs
    out_height = (x.shape[2] - 1) * STRIDE - 2 * PADDING + DILATION * (w.shape[2] - 1) + 1
    out_width = (x.shape[3] - 1) * STRIDE - 2 * PADDING + DILATION * (w.shape[3] - 1) + 1
    y = krn.empty((x.shape[0], w.shape[1] * GROUPS, out_height, out_width), dtype=T.f32, device=device)
    bench(conv_transpose2d)(
        krn.tensor(np.ascontiguousarray(x), device=device),
        krn.tensor(np.ascontiguousarray(w), device=device),
        y,
        T.i64(STRIDE),
        T.i64(PADDING),
        T.i64(DILATION),
        T.i64(GROUPS),
    )
    data.check(y.numpy())
