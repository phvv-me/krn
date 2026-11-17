"""KernelBench level 1, problem 54 in krn: a gather over the output volume, one item per output element, summing the
input voxels that its strided, dilated taps read, for every input channel of its group and every kernel tap. Stride,
padding, dilation and groups are kernel arguments per spatial axis, and groups is one; the kernel extents and the
channels per group are read from the weights."""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

STRIDE, PADDING, DILATION, GROUPS = (1, 1, 1), (0, 0, 0), (1, 1, 1), 1


@kernel
def conv3d(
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
        out_per_group = w.shape[0] // groups
        group = oc // out_per_group
        in_per_group = w.shape[1]
        acc = T.f32(0)
        for ic in range(in_per_group):
            channel = group * in_per_group + ic
            for s in range(w.shape[2]):
                for u in range(w.shape[3]):
                    for v in range(w.shape[4]):
                        a = p * stride_d - padding_d + s * dilation_d
                        b = r * stride_h - padding_h + u * dilation_h
                        e = c * stride_w - padding_w + v * dilation_w
                        if a >= 0 and a < x.shape[2] and b >= 0 and b < x.shape[3] and e >= 0 and e < x.shape[4]:
                            acc = acc + x[n, channel, a, b, e] * w[oc, ic, s, u, v]
        y[n, oc, p, r, c] = acc


@setup
def check(data, bench, device):
    x, w = data.inputs
    out = [
        (size + 2 * pad - dil * (k - 1) - 1) // st + 1
        for size, pad, dil, k, st in zip(x.shape[2:], PADDING, DILATION, w.shape[2:], STRIDE, strict=True)
    ]
    y = krn.empty((x.shape[0], w.shape[0], *out), dtype=T.f32, device=device)
    bench(conv3d)(
        krn.tensor(np.ascontiguousarray(x), device=device),
        krn.tensor(np.ascontiguousarray(w), device=device),
        y,
        *(T.i64(v) for v in (*STRIDE, *PADDING, *DILATION)),
        T.i64(GROUPS),
    )
    data.check(y.numpy())
