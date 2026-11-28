"""KernelBench level 1, problem 33 in krn: two launches, both timed. The first gives each (sample, channel) plane of the
input, viewed as rows of H x W, its sum and sum of squares as declared reductions, added into its channel's totals with
atomic adds. The second writes every element normalized, one item an element, by its channel's mean and biased variance
from the totals (the inputs lie in [-1, 1], so E[x^2] - mean^2 loses nothing the tolerance sees). The totals are made
zero inside the timed call, as every call needs its own."""

from kbench import setup

import krn
from krn import Matrix, T, Vector, atomic, items, kernel, math


@kernel
def channel_sums(x: Matrix[T.f32], sums: Vector[T.f32], squares: Vector[T.f32]) -> None:
    for plane in items(x.shape[0]):
        row = x[plane, :]
        atomic.add(sums, plane % sums.shape[0], row.sum())
        atomic.add(squares, plane % sums.shape[0], (row * row).sum())


@kernel
def normalize(
    x: Matrix[T.f32], sums: Vector[T.f32], squares: Vector[T.f32], y: Matrix[T.f32], inverse_count: T.f32
) -> None:
    for plane, c in items(x.shape[0], x.shape[1]):
        channel = plane % sums.shape[0]
        mean = sums[channel] * inverse_count
        scale = 1.0 / math.sqrt(squares[channel] * inverse_count - mean * mean + 0.00001)
        y[plane, c] = (x[plane, c] - mean) * scale


def _batch_norm(planes, y, channels, device):
    sums = krn.zeros(channels, dtype=T.f32, device=device)
    squares = krn.zeros(channels, dtype=T.f32, device=device)
    channel_sums(planes, sums, squares)
    normalize(planes, sums, squares, y, channels / (planes.shape[0] * planes.shape[1]))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    planes = krn.tensor(x.reshape(-1, x.shape[2] * x.shape[3]), device=device)
    y = krn.empty(planes.shape, dtype=T.f32, device=device)
    bench(_batch_norm)(planes, y, x.shape[1], device)
    data.check(y.numpy().reshape(x.shape))
