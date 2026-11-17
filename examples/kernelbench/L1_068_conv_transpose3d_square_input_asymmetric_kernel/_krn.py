"""KernelBench level 1, problem 68 in krn: a gather over the output volume, one item per output element, summing
the input voxels whose box covers it for every input channel of its group and every kernel position. Stride, padding,
dilation and groups are kernel arguments; the kernel extents are read from the weights.
"""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

STRIDE, PADDING, DILATION, GROUPS = 1, 0, 1, 1


@kernel
def conv_transpose3d(
    x: Tensor[T.f32, T.L[5]],
    w: Tensor[T.f32, T.L[5]],
    y: Tensor[T.f32, T.L[5]],
    stride: T.i64,
    padding: T.i64,
    dilation: T.i64,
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
                        a = p + padding - s * dilation
                        b = r + padding - u * dilation
                        e = c + padding - v * dilation
                        if a >= 0 and b >= 0 and e >= 0 and a % stride == 0 and b % stride == 0 and e % stride == 0:
                            i = a // stride
                            j = b // stride
                            k = e // stride
                            if i < x.shape[2] and j < x.shape[3] and k < x.shape[4]:
                                acc = acc + x[n, channel, i, j, k] * w[channel, local, s, u, v]
        y[n, oc, p, r, c] = acc


@setup
def check(data, bench, device):
    x, w = data.inputs
    out = [(x.shape[2 + i] - 1) * STRIDE - 2 * PADDING + DILATION * (w.shape[2 + i] - 1) + 1 for i in range(3)]
    y = krn.empty((x.shape[0], w.shape[1] * GROUPS, *out), dtype=T.f32, device=device)
    bench(conv_transpose3d)(
        krn.tensor(np.ascontiguousarray(x), device=device),
        krn.tensor(np.ascontiguousarray(w), device=device),
        y,
        T.i64(STRIDE),
        T.i64(PADDING),
        T.i64(DILATION),
        T.i64(GROUPS),
    )
    data.check(y.numpy())
