"""KernelBench level 1, problem 74 in krn: a gather over the output span, one item per output element, summing the input
samples whose strided, dilated tap lands on it, for every input channel of its group and every kernel position.
Stride, padding, dilation and groups are kernel arguments; the kernel extent is read from the weights. Output padding
only sizes the output, so the kernel takes no argument for it."""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

STRIDE, PADDING, OUTPUT_PADDING, DILATION, GROUPS = 1, 0, 0, 3, 1


@kernel
def conv_transpose1d(
    x: Tensor[T.f32, T.L[3]],
    w: Tensor[T.f32, T.L[3]],
    y: Tensor[T.f32, T.L[3]],
    stride: T.i64,
    padding: T.i64,
    dilation: T.i64,
    groups: T.i64,
) -> None:
    for n, oc, p in items(y.shape[0], y.shape[1], y.shape[2]):
        per_group = y.shape[1] // groups
        group = oc // per_group
        local = oc - group * per_group
        in_per_group = x.shape[1] // groups
        acc = T.f32(0)
        for ic in range(in_per_group):
            channel = group * in_per_group + ic
            for s in range(w.shape[2]):
                a = p + padding - s * dilation
                i = a // stride
                if a >= 0 and a % stride == 0 and i < x.shape[2]:
                    acc = acc + x[n, channel, i] * w[channel, local, s]
        y[n, oc, p] = acc


@setup
def check(data, bench, device):
    x, w = data.inputs
    length = (x.shape[2] - 1) * STRIDE - 2 * PADDING + DILATION * (w.shape[2] - 1) + OUTPUT_PADDING + 1
    y = krn.empty((x.shape[0], w.shape[1] * GROUPS, length), dtype=T.f32, device=device)
    bench(conv_transpose1d)(
        krn.tensor(np.ascontiguousarray(x), device=device),
        krn.tensor(np.ascontiguousarray(w), device=device),
        y,
        T.i64(STRIDE),
        T.i64(PADDING),
        T.i64(DILATION),
        T.i64(GROUPS),
    )
    data.check(y.numpy())
