from .. import Items, Vector, atomic, grid, kernel
from .. import types as T


@kernel
def count_keys(keys: Vector[T.i32], counts: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < keys.shape[0]:
        atomic.add(counts, keys[i], 1)


@kernel
def sum_keys(keys: Vector[T.i32], weights: Vector[T.f32], sums: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < keys.shape[0]:
        atomic.add(sums, keys[i], weights[i])


def histogram(keys: Vector[T.i32], bins: int, weights: Vector[T.f32] | None = None) -> Vector[T.i32] | Vector[T.f32]:
    """The counts, or the weight sums with `weights`, of each of `bins` bins, on the device of `keys`."""
    device, count = keys.device, keys.shape[0]
    if count:
        low, high = int(keys.min().numpy()), int(keys.max().numpy())
        if low < 0 or high >= bins:
            key = low if low < 0 else high
            raise ValueError(f"histogram key {key} is outside the {bins} bins 0 to {bins - 1}: no bin holds it")
    if weights is None:
        counts = device._full(T.i32, bins, 0)
        if count:
            count_keys[device](keys, counts, launch=Items(count))
        return counts
    sums = device._full(T.f32, bins, 0)
    if count:
        sum_keys[device](keys, weights, sums, launch=Items(count))
    return sums
