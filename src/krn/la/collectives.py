"""Reductions across registers and warp lanes."""

from .. import block, kernel, math, static_assert, target, warp
from ..types import fp, u32


@kernel
def butterfly_steps(width: int) -> int:
    return width.bit_length() - 1


@kernel
def pairwise_levels(count: int) -> int:
    return (count - 1).bit_length()


@kernel
def pairwise_sum[F: fp](values: list[F], count: int) -> F:
    """Sum adjacent pairs, carrying the last term at odd levels."""
    static_assert(count > 0, "expected a nonempty sum")
    for step in [s for s in range(pairwise_levels(count))]:
        values = _pairs(values, count, 1 << step)
    return values[0]


@kernel
def _pairs[F: fp](values: list[F], count: int, stride: int) -> list[F]:
    return [
        values[i] + values[i + stride] if i % (2 * stride) == 0 and i + stride < count else values[i]
        for i in range(count)
    ]


@kernel
def lane_sum[F: fp](x: F, groups: int = 1) -> F:
    """Reduce each of the equal, contiguous lane groups independently."""
    static_assert(target.warp_size & (target.warp_size - 1) == 0, "the lane count must be a power of two")
    static_assert(groups > 0 and target.warp_size % groups == 0, "the groups must divide a warp")
    for step in range(butterfly_steps(target.warp_size // groups)):
        x += warp.shfl_xor(x, 1 << step)
    return x


@kernel
def striped_sum[F: fp](value: F, stride: int) -> F:
    """Reduce each set of lanes with the same index modulo stride."""
    static_assert(stride > 0 and target.warp_size % stride == 0, "the stride must divide a warp")
    for step in range(butterfly_steps(target.warp_size // stride)):
        value += warp.shfl_xor(value, stride << step)
    return value


@kernel
def reduce_scatter_sum[F: fp](values: list[F], width: int, stride: int = 1) -> F:
    """Lane i returns sum(values[i // stride]) over lanes with equal i % stride."""
    static_assert(target.warp_size & (target.warp_size - 1) == 0, "the lane count must be a power of two")
    static_assert(stride > 0 and target.warp_size % stride == 0, "stride must divide a warp")
    static_assert(0 < width <= target.warp_size // stride, "assign at most one result per lane")
    lane = block.thread_rank() % target.warp_size
    for step in [i for i in range(butterfly_steps(target.warp_size // stride))]:
        distance = stride << step
        count = (width + (1 << step) - 1) >> step
        values = _exchange(values, lane, distance, width, count)
    return values[0]


@kernel
def _exchange[F: fp](values: list[F], lane: u32, distance: int, width: int, count: int) -> list[F]:
    odd = (lane & distance) != 0
    half = (count + 1) // 2
    even = [values[2 * j] for j in range(half)]
    other = [values[min(2 * j + 1, count - 1)] for j in range(half)]
    keep = [math.where(odd, other[j], x) for j, x in enumerate(even)]
    send = [math.where(odd, x, other[j]) for j, x in enumerate(even)]
    return [keep[j] + warp.shfl_xor(send[j], distance) if j < half else values[j] for j in range(width)]
