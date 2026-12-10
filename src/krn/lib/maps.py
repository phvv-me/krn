from functools import cache

from .. import Tiles, Vector, block, items, kernel
from .. import types as T
from ..facts.targets import NV, Apple
from ..frontend.geometry import Blocks

# (run, threads) of a block by vendor, 0 threads the default; measured in roadmap board-campaigns.md#board-7.
APPLE_RUN = (4096, 0)
NV_RUN = (1024, 256)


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
def _launch(length: int, run: int, threads: int) -> Tiles | Blocks:
    tiles = Tiles((length,), (run,))
    return tiles if not threads else Blocks(x=tiles.blocks.x, y=1, z=1, threads=threads)


def each[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn, acc: type[A]) -> None:
    """`y[i] = fn(x[i])` for every element, `fn` computed in `acc` and rounded once to the element type.

    `fn` is a kernel or a function of `krn.math`. On a GPU it runs as tiles (`runs`) of the vendor's run, which its
    lanes read and write in vector accesses; on the CPU an element a thread (`elements`)."""
    target = x.device.target
    if (schedule := APPLE_RUN if isinstance(target, Apple) else NV_RUN if isinstance(target, NV) else None) is None:
        elements(x, y, fn, acc)
    else:
        run, threads = schedule
        runs(x, y, fn, acc, run, launch=_launch(x.shape[0], run, threads))
