"""KernelBench level 1, problem 67 in krn: a gather over the output, one item per output element, summing the input
samples that its strided, dilated taps read, for every input channel of its group and every kernel tap. Stride,
padding, dilation and groups are kernel arguments; the kernel extent and the channels per group are read from the
weights."""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel

STRIDE, PADDING, DILATION, GROUPS = 1, 0, 1, 1


@kernel
def conv1d(
    x: Tensor[T.f32, T.L[3]],
    w: Tensor[T.f32, T.L[3]],
    y: Tensor[T.f32, T.L[3]],
    stride: T.i64,
    padding: T.i64,
    dilation: T.i64,
    groups: T.i64,
) -> None:
    for n, oc, p in items(y.shape[0], y.shape[1], y.shape[2]):
        out_per_group = w.shape[0] // groups
        group = oc // out_per_group
        in_per_group = w.shape[1]
        acc = T.f32(0)
        for ic in range(in_per_group):
            channel = group * in_per_group + ic
            for s in range(w.shape[2]):
                i = p * stride - padding + s * dilation
                if i >= 0 and i < x.shape[2]:
                    acc = acc + x[n, channel, i] * w[oc, ic, s]
        y[n, oc, p] = acc


@setup
def check(data, bench, device):
    x, w = data.inputs
    length = (x.shape[2] + 2 * PADDING - DILATION * (w.shape[2] - 1) - 1) // STRIDE + 1
    y = krn.empty((x.shape[0], w.shape[0], length), dtype=T.f32, device=device)
    bench(conv1d)(
        krn.tensor(np.ascontiguousarray(x), device=device),
        krn.tensor(np.ascontiguousarray(w), device=device),
        y,
        T.i64(STRIDE),
        T.i64(PADDING),
        T.i64(DILATION),
        T.i64(GROUPS),
    )
    data.check(y.numpy())
