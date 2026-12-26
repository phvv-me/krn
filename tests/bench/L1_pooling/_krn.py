"""KernelBench level 1, the poolings in krn: one kernel a rank, an output element a thread, which folds the taps of its
window that lie inside the input. A maximum starts at -inf and keeps the larger value; a mean starts at zero, adds,
and scales by one over the whole window, padding counted."""

from kbench import setup

import krn
from krn import Kernel, Matrix, T, Tensor, items, kernel, math
from tests.bench.common.py.block_operands import measure, place_inputs
from tests.bench.L1_pooling.common import output_shape


@kernel
def larger(found: T.f32, value: T.f32) -> T.f32:
    return max(found, value)


@kernel
def added(found: T.f32, value: T.f32) -> T.f32:
    return found + value


@kernel
def pool1d[E: T.fp](
    x: Matrix[E],
    y: Matrix[E],
    size: T.i64,
    stride: T.i64,
    padding: T.i64,
    dilation: T.i64,
    start: T.f32,
    scale: T.f32,
    *,
    fold: Kernel[..., T.f32],
) -> None:
    for r, o in items(y):
        found = start
        for t in range(size):
            i = o * stride - padding + t * dilation
            if i >= 0 and i < x.shape[1]:
                found = fold(found, x[r, i].to(T.f32))
        y[r, o] = found * scale


@kernel
def pool2d[E: T.fp](
    x: Tensor[E, T.L[3]],
    y: Tensor[E, T.L[3]],
    size: T.i64,
    stride: T.i64,
    padding: T.i64,
    dilation: T.i64,
    start: T.f32,
    scale: T.f32,
    *,
    fold: Kernel[..., T.f32],
) -> None:
    for n, r, c in items(y):
        found = start
        for u in range(size):
            for v in range(size):
                i = r * stride - padding + u * dilation
                j = c * stride - padding + v * dilation
                if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2]:
                    found = fold(found, x[n, i, j].to(T.f32))
        y[n, r, c] = found * scale


@kernel
def pool3d[E: T.fp](
    x: Tensor[E, T.L[4]],
    y: Tensor[E, T.L[4]],
    size: T.i64,
    stride: T.i64,
    padding: T.i64,
    dilation: T.i64,
    start: T.f32,
    scale: T.f32,
    *,
    fold: Kernel[..., T.f32],
) -> None:
    for n, a, b, c in items(y):
        found = start
        for u in range(size):
            for v in range(size):
                for w in range(size):
                    i = a * stride - padding + u * dilation
                    j = b * stride - padding + v * dilation
                    k = c * stride - padding + w * dilation
                    if i >= 0 and i < x.shape[1] and j >= 0 and j < x.shape[2] and k >= 0 and k < x.shape[3]:
                        found = fold(found, x[n, i, j, k].to(T.f32))
        y[n, a, b, c] = found * scale


POOLS = {1: pool1d, 2: pool2d, 3: pool3d}
WINDOW = (("kernel", 0), ("stride", 1), ("padding", 0), ("dilation", 1))


@setup
def check(data, bench, device):
    (x,), unpack = place_inputs(data, device)
    params = data.params
    size, stride, padding, dilation = (params.get(name, default) for name, default in WINDOW)
    spatial = x.shape[2:]
    shape = output_shape(x.shape, size, stride, padding, dilation)
    y = krn.empty((x.shape[0] * x.shape[1], *shape[2:]), dtype=x.dtype, device=device)
    held = x.reshape(-1, *spatial)
    start, scale, fold = (-math.inf, 1.0, larger) if params["kind"] == "max" else (0.0, size ** -len(spatial), added)
    measure(bench, unpack, POOLS[len(spatial)], held, y, size, stride, padding, dilation, start, scale, fold=fold)
    data.check(y.numpy().reshape(shape))
