"""KernelBench level 1, problem 75 in krn: a gather over the output plane, one item per output element, summing the
input pixels whose strided, dilated tap lands on it, for every input channel of its group and every kernel tap.
Stride, padding and dilation are kernel arguments per spatial axis, and groups is one; the kernel extents are read
from the weights. Output padding only sizes the output, so the kernel takes no argument for it."""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 3), (1, 2), (0, 0), (2, 1), 4


@kernel
def conv_transpose2d(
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
        per_group = y.shape[1] // groups
        group = oc // per_group
        local = oc - group * per_group
        in_per_group = x.shape[1] // groups
        acc = T.f32(0)
        for ic in range(in_per_group):
            channel = group * in_per_group + ic
            for u in range(w.shape[2]):
                for v in range(w.shape[3]):
                    a = r + padding_h - u * dilation_h
                    b = c + padding_w - v * dilation_w
                    if a >= 0 and b >= 0 and a % stride_h == 0 and b % stride_w == 0:
                        i = a // stride_h
                        j = b // stride_w
                        if i < x.shape[2] and j < x.shape[3]:
                            acc = acc + x[n, channel, i, j] * w[channel, local, u, v]
        y[n, oc, r, c] = acc


@setup
def check(data, bench, device):
    x, w = data.inputs
    out = [
        (size - 1) * st - 2 * pad + dil * (k - 1) + op + 1
        for size, st, pad, dil, k, op in zip(
            x.shape[2:], STRIDE, PADDING, DILATION, w.shape[2:], OUTPUT_PADDING, strict=True
        )
    ]
    y = krn.empty((x.shape[0], w.shape[1] * GROUPS, *out), dtype=T.f32, device=device)
    bench(conv_transpose2d)(
        krn.tensor(np.ascontiguousarray(x), device=device),
        krn.tensor(np.ascontiguousarray(w), device=device),
        y,
        *(T.i64(v) for v in (*STRIDE, *PADDING, *DILATION)),
        T.i64(GROUPS),
    )
    data.check(y.numpy())
