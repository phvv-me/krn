from collections.abc import Iterator

from .. import Blocks, T, block, kernel
from ..compiler.contract import NumericContract, ReductionOrder
from ..facts.targets import Target
from ..runtime.api import COUNT_MAX
from ..runtime.settings import current_settings
from ..types.numbers.floating import FloatingPoint, name_of


def launches(
    count: int, limits: tuple[int, int, int] | None, threads: int | None = None
) -> Iterator[tuple[int, Blocks]]:
    """Cover contiguous tiles in chunks that fit the device's x-axis."""
    width = min(limits[0], COUNT_MAX) if limits else COUNT_MAX
    for first in range(0, count, width):
        yield first, Blocks(min(count - first, width), threads=threads)


def grid_limits(limits: tuple[int, int, int] | None) -> tuple[int, int, int]:
    """The most blocks a launch takes along x, y and z."""
    x, y, z = limits or (COUNT_MAX,) * 3
    return min(x, COUNT_MAX), min(y, COUNT_MAX), min(z, COUNT_MAX)


def spans(count: int, limit: int) -> Iterator[tuple[int, int]]:
    """The first index and length of each run covering `count` indices in order, `limit` at most each."""
    return ((first, min(limit, count - first)) for first in range(0, count, limit))


def takes_whole_tiles(target: Target, dtype: type[FloatingPoint], contract: NumericContract | None = None) -> bool:
    """Whether the matrix unit of `target` multiplies whole 32 by 32 tiles of `dtype` under `contract`.

    The unit sums in its own order, so a contract that names another leaves the product to the lanes. With none given
    it is the scope's."""
    if name_of(dtype) not in {left for left, *_ in target.tensor_ops}:
        return False
    asked = contract or NumericContract(reproducibility=current_settings().numerics.reproducibility)
    return asked.reduction_order is ReductionOrder.ROUTINE


@kernel
def split_index(index: T.i64, length: T.i64 | int) -> tuple[T.i64, T.i64]:
    """Unflatten a nonnegative index on a nonempty grid axis."""
    size = T.u64(length)
    divisor = size if size != 0 else T.u64(1)
    return T.i64(T.u64(index) // divisor), T.i64(T.u64(index) % divisor)


@kernel
def coordinates(first: T.i64, columns: int, rows: int) -> tuple[T.i64, T.i64, T.i64]:
    """The column, row and plane of a logical tile, in x-fastest order."""
    tile = first + block.index().x
    strip, column = split_index(tile, columns)
    plane, row = split_index(strip, rows)
    return column, row, plane
