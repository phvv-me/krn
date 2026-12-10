from collections.abc import Iterator

from .. import Blocks, T, block, kernel
from ..runtime.api import COUNT_MAX


def launches(
    count: int, limits: tuple[int, int, int] | None, threads: int | None = None
) -> Iterator[tuple[int, Blocks]]:
    """Cover contiguous tiles in chunks that fit the device's x-axis."""
    width = min(limits[0], COUNT_MAX) if limits else COUNT_MAX
    for first in range(0, count, width):
        yield first, Blocks(min(count - first, width), threads=threads)


@kernel
def coordinates(first: T.i64, columns: int, rows: int):
    """The column, row and plane of a logical tile, in x-fastest order."""
    tile = first + block.index().x
    strip = tile // columns
    return tile % columns, strip % rows, strip // rows
