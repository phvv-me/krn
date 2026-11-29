"""KernelBench level 1, the convolutions in krn: `krn.lib.convolution.Conv`. On an NVIDIA device it is cuDNN's
convolution and on an Apple GPU MPSGraph's. Elsewhere it is krn's family kernel, which sums, over the kernel's taps,
matrix products of tiles read straight from the input and the weights; that kernel takes no stride yet, so there a
strided problem runs a written kernel: an output element a thread, which walks its group's input channels and the
taps that land inside the input (forward) or on a stride (transposed)."""

from kbench import setup

import krn
from krn import T, Tensor, items, kernel
from krn.lang.apple import mpsgraph
from krn.lang.nv import cudnn
from krn.lib.convolution import Conv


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
        acc = 0.0
        for ic in range(in_per_group):
            channel = group * in_per_group + ic
            for s in range(w.shape[2]):
                i = p * stride - padding + s * dilation
                if i >= 0 and i < x.shape[2]:
                    acc = acc + x[n, channel, i] * w[oc, ic, s]
        y[n, oc, p] = acc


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
        acc = 0.0
        for ic in range(w.shape[1]):
            for u in range(w.shape[2]):
                for v in range(w.shape[3]):
                    i = r * stride_h - padding_h + u * dilation_h
                    j = c * stride_w - padding_w + v * dilation_w
                    if i >= 0 and i < x.shape[2] and j >= 0 and j < x.shape[3]:
                        acc = acc + x[n, first + ic, i, j] * w[oc, ic, u, v]
        y[n, oc, r, c] = acc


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
        acc = 0.0
        for ic in range(in_per_group):
            channel = group * in_per_group + ic
            for s in range(w.shape[2]):
                a = p + padding - s * dilation
                i = a // stride
                if a >= 0 and a % stride == 0 and i < x.shape[2]:
                    acc = acc + x[n, channel, i] * w[channel, local, s]
        y[n, oc, p] = acc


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
        acc = 0.0
        for ic in range(in_per_group):
            channel = group * in_per_group + ic
            for s in range(w.shape[2]):
                for u in range(w.shape[3]):
                    a = r + padding_h - s * dilation_h
                    b = c + padding_w - u * dilation_w
                    if a >= 0 and b >= 0 and a % stride_h == 0 and b % stride_w == 0:
                        i = a // stride_h
                        j = b // stride_w
                        if i < x.shape[2] and j < x.shape[3]:
                            acc = acc + x[n, channel, i, j] * w[channel, local, s, u]
        y[n, oc, r, c] = acc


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
        acc = 0.0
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


WRITTEN = {
    (False, 1): conv1d,
    (False, 2): conv2d,
    (True, 1): conv_transpose1d,
    (True, 2): conv_transpose2d,
    (True, 3): conv_transpose3d,
}
DEFAULTS = (("stride", 1), ("padding", 0), ("dilation", 1), ("output_padding", 0))


@setup
def check(data, bench, device):
    x, w = (krn.tensor(a, device=device) for a in data.inputs)
    params = data.params
    rank = len(x.shape) - 2
    transposed, groups = (
        params.get("transposed", False),
        x.shape[1] if params.get("depthwise") else params.get("groups", 1),
    )
    stride, padding, dilation, extra = (
        value if isinstance(value := params.get(name, default), list) else [value] * rank for name, default in DEFAULTS
    )
    if set(stride) == {1} or cudnn.takes(x) or mpsgraph.takes(x, w):
        conv = Conv(
            stride=tuple(stride),
            padding=tuple(padding),
            dilation=tuple(dilation),
            groups=groups,
            transposed=transposed,
            output_padding=tuple(extra),
        )
        data.check(bench(conv)(x, w).numpy())
        return
    window = zip(x.shape[2:], w.shape[2:], stride, padding, dilation, extra, strict=True)
    if transposed:
        out = [(size - 1) * s - 2 * p + d * (k - 1) + e + 1 for size, k, s, p, d, e in window]
        y = krn.empty((x.shape[0], w.shape[1] * groups, *out), dtype=T.f32, device=device)
    else:
        out = [(size + 2 * p - d * (k - 1) - 1) // s + 1 for size, k, s, p, d, _ in window]
        y = krn.empty((x.shape[0], w.shape[0], *out), dtype=T.f32, device=device)
    bench(WRITTEN[transposed, rank])(x, w, y, *stride, *padding, *dilation, groups)
    data.check(y.numpy())
