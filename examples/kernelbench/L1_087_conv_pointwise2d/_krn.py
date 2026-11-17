"""KernelBench level 1, problem 87 in krn: one item per output element, which sums the products of the input channels at
its pixel against the filter row of its output channel, in a loop. The one grouped two-dimensional kernel serves it with
a one by one window, so the stride, padding, dilation and groups are fixed at one, zero, one and one here.
"""

import numpy as np
from kbench import setup

import krn
from krn import T, Tensor, items, kernel


@kernel
def pointwise_conv2d(
    x: Tensor[T.f32, T.L[4]],
    w: Tensor[T.f32, T.L[4]],
    y: Tensor[T.f32, T.L[4]],
) -> None:
    for n, oc, r, c in items(y.shape[0], y.shape[1], y.shape[2], y.shape[3]):
        acc = T.f32(0)
        for ic in range(w.shape[1]):
            acc = acc + x[n, ic, r, c] * w[oc, ic, 0, 0]
        y[n, oc, r, c] = acc


@setup
def check(data, bench, device):
    x, w = data.inputs
    y = krn.empty((x.shape[0], w.shape[0], x.shape[2], x.shape[3]), dtype=T.f32, device=device)
    bench(pointwise_conv2d)(
        krn.tensor(np.ascontiguousarray(x), device=device),
        krn.tensor(np.ascontiguousarray(w), device=device),
        y,
    )
    data.check(y.numpy())
