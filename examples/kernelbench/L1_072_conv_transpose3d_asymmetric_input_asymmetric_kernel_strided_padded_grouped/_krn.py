"""KernelBench level 1, problem 72 in krn: a gather over the output volume, one item per output element, summing the
input voxels whose strided, dilated tap lands on it, for every input channel of its group and every kernel tap. Stride,
padding and dilation are kernel arguments per spatial axis, and groups is one; the kernel extents are read from the
weights. Output padding only sizes the output, so the kernel takes no argument for it.
"""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = (2, 2, 2), (1, 2, 3), (1, 1, 1), (1, 1, 1), 4


@kernel
def conv_transpose3d(
    x: Tensor[T.f32, T.L[5]],
    w: Tensor[T.f32, T.L[5]],
    y: Tensor[T.f32, T.L[5]],
    stride_d: T.i64,
    stride_h: T.i64,
    stride_w: T.i64,
    padding_d: T.i64,
    padding_h: T.i64,
    padding_w: T.i64,
    dilation_d: T.i64,
    dilation_h: T.i64,
    dilation_w: T.i64,
    groups: T.i64,
) -> None:
    for n, oc, p, r, c in items(y.shape[0], y.shape[1], y.shape[2], y.shape[3], y.shape[4]):
        per_group = y.shape[1] // groups
        group = oc // per_group
        local = oc - group * per_group
        in_per_group = x.shape[1] // groups
        acc = T.f32(0)
        for ic in range(in_per_group):
            channel = group * in_per_group + ic
            for s in range(w.shape[2]):
                for u in range(w.shape[3]):
                    for v in range(w.shape[4]):
                        a = p + padding_d - s * dilation_d
                        b = r + padding_h - u * dilation_h
                        e = c + padding_w - v * dilation_w
                        if (
                            a >= 0
                            and b >= 0
                            and e >= 0
                            and a % stride_d == 0
                            and b % stride_h == 0
                            and e % stride_w == 0
                        ):
                            i = a // stride_d
                            j = b // stride_h
                            k = e // stride_w
                            if i < x.shape[2] and j < x.shape[3] and k < x.shape[4]:
                                acc = acc + x[n, channel, i, j, k] * w[channel, local, s, u, v]
        y[n, oc, p, r, c] = acc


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
    bench(conv_transpose3d)(
        krn.tensor(np.ascontiguousarray(x), device=device),
        krn.tensor(np.ascontiguousarray(w), device=device),
        y,
        *(T.i64(v) for v in (*STRIDE, *PADDING, *DILATION)),
        T.i64(GROUPS),
    )
    data.check(y.numpy())
