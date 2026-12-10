from functools import cache

from .. import Tiles, Vector, block, items, kernel
from .. import types as T
from ..facts.targets import NV, Apple
from ..frontend.geometry import Blocks

# (run, threads) of a block by vendor, 0 threads the default; measured in roadmap board-campaigns.md#board-7.
APPLE_RUN = (4096, 0)
NV_RUN = (1024, 256)
SHORTEST = 32  # a SIMD group on Apple and a warp on NV: a narrower tile leaves the same lanes idle


@kernel
def elements[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn, acc: type[A]) -> None:
    """`y[i] = fn(x[i])`, an element a thread."""
    for i in items(x):
        element = x[i]
        y[i] = fn(element.to(acc)).to(element.dtype)


@kernel
def runs[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn, acc: type[A], run: int) -> None:
    """`y = fn(x)` over one run of `run` elements a block.

    The run is a tile its lanes read and write in vector accesses."""
    cols = block.tile(run)
    y[cols] = fn(x[cols].to(acc)).to(x.dtype)


@cache
def _launch(length: int, run: int, threads: int) -> tuple[int, Tiles | Blocks]:
    """A tile's run for `length` elements, and its launch.

    The run is the vendor's `run`, or the length's power of two from `SHORTEST` where that is shorter: every lane of a
    tile computes the function, so a 4096-wide tile of `cos` kept the M4 GPU busy 12.9 us for one element, against 6 to
    7 us at runs of 32 to 1024 (`tests/hardware/floor/tiles.py`).
    """
    run = min(run, max(SHORTEST, 1 << (length - 1).bit_length()))
    tiles = Tiles((length,), (run,))
    return run, tiles if not threads else Blocks(x=tiles.blocks.x, y=1, z=1, threads=min(threads, run))


def each[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn, acc: type[A]) -> None:
    """`y[i] = fn(x[i])` for every element, `fn` computed in `acc` and rounded once to the element type.

    `fn` is a kernel or a function of `krn.math`. On a GPU it runs as tiles (`runs`) of the vendor's run, or shorter for
    a short vector, which its lanes read and write in vector accesses; on the CPU an element a thread (`elements`)."""
    target = x.device.target
    if (schedule := APPLE_RUN if isinstance(target, Apple) else NV_RUN if isinstance(target, NV) else None) is None:
        elements(x, y, fn, acc)
    else:
        run, launch = _launch(x.shape[0], *schedule)
        runs(x, y, fn, acc, run, launch=launch)
