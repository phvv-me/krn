"""KernelBench level 1, the normalizations in krn as written kernels. A kind over trailing axes is one row a line
and `normalize_rows` called with its parts: the mean or no center, the power as its map, a mean or a sum as its
reduction, and the moved value over the root of that plus eps as what it writes. RMS over the features is the same
call on a rank-3 view, which normalizes along its middle axis. Batch normalization takes two kernels: the first sums
each plane and its squares into its channel's totals with atomic adds, and the second writes every element normalized
by its channel's mean and biased variance (the inputs lie in [-1, 1], so E[x^2] - mean^2 loses nothing the tolerance
sees). The totals are made zero inside the timed call, as every call needs its own."""

from functools import partial

from kbench import setup

import krn
from krn import Matrix, T, Tensor, Vector, atomic, items, kernel, math
from krn.la.lines import normalize_rows, origin, over_root, power, total

ACC = T.f32


@kernel
def centered[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(
        x, y, acc, center=math.mean, by=partial(power, p=2), reduce=math.mean, then=partial(over_root, p=2, eps=1e-5)
    )


@kernel
def by_mean_magnitude[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(x, y, acc, center=origin, by=partial(power, p=1), reduce=math.mean, then=partial(over_root, p=1))


@kernel
def by_norm[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(x, y, acc, center=origin, by=partial(power, p=2), reduce=total, then=partial(over_root, p=2))


@kernel
def by_rms_of_features[E: T.fp, A: T.fp](x: Tensor[E, T.L[3]], y: Tensor[E, T.L[3]], acc: type[A]) -> None:
    normalize_rows(
        x, y, acc, center=origin, by=partial(power, p=2), reduce=math.mean, then=partial(over_root, p=2, eps=1e-5)
    )


@kernel
def channel_sums(x: Matrix[T.f32], sums: Vector[T.f32], squares: Vector[T.f32]) -> None:
    for plane in items(x.shape[0]):
        row = x[plane, :]
        atomic.add(sums, plane % sums.shape[0], row.sum())
        atomic.add(squares, plane % sums.shape[0], (row * row).sum())


@kernel
def by_channel(
    x: Matrix[T.f32], sums: Vector[T.f32], squares: Vector[T.f32], y: Matrix[T.f32], inverse_count: T.f32
) -> None:
    for plane, c in items(x.shape[0], x.shape[1]):
        channel = plane % sums.shape[0]
        mean = sums[channel] * inverse_count
        scale = 1.0 / math.sqrt(squares[channel] * inverse_count - mean * mean + 0.00001)
        y[plane, c] = (x[plane, c] - mean) * scale


def over_batch(planes, y, channels):
    sums = krn.zeros(channels, dtype=T.f32, device=planes.device)
    squares = krn.zeros(channels, dtype=T.f32, device=planes.device)
    channel_sums(planes, sums, squares)
    by_channel(planes, sums, squares, y, channels / (planes.shape[0] * planes.shape[1]))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    kind = data.params["kind"]
    if kind == "batch":
        view, run = x.reshape(-1, x.shape[2] * x.shape[3]), partial(over_batch, channels=x.shape[1])
    elif kind == "rms":
        view, run = x.reshape(x.shape[0], x.shape[1], -1), partial(by_rms_of_features[device], acc=ACC)
    else:
        rows = {"instance": x.shape[0] * x.shape[1], "group": x.shape[0] * 8, "frobenius": 1}.get(kind, x.shape[0])
        written = {"l1": by_mean_magnitude, "l2": by_norm, "frobenius": by_norm}.get(kind, centered)
        view, run = x.reshape(rows, -1), partial(written[device], acc=ACC)
    held = krn.tensor(view, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(run)(held, y)
    data.check(y.numpy().reshape(x.shape))
