from functools import lru_cache

from .. import Kernel, Tile, Vector, block, items, kernel
from .. import types as T
from .._internals.arithmetic import ceildiv
from ..constants import SHAPES
from ..facts.targets import NV, Apple, Target
from ..frontend.geometry import Blocks

RUN = 1024
SHORTEST = 32
THREADS = 256


@kernel
def elements[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn: Kernel[..., A], acc: type[A]) -> None:
    """`y[i] = fn(x[i])`, an element a thread."""
    for i in items(x):
        element = x[i]
        y[i] = fn(element.to(acc)).to(element.dtype)


@kernel
def runs[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn: Kernel[..., Tile[A]], acc: type[A], run: int) -> None:
    """`y = fn(x)` over one run of `run` elements a block.

    The run is a tile its lanes read and write in vector accesses."""
    cols = block.tile(run)
    y[cols] = fn(x[cols].to(acc)).to(x.dtype)


@lru_cache(maxsize=SHAPES)
def _launch(target: type[Target], length: int) -> tuple[int, Blocks | None]:
    """A tile's run for `length` elements on a target of the class `target`, and its launch.

    The launch is None for a target with no run (a CPU's).

    The run is `RUN`, or the length's power of two from `SHORTEST` where that is shorter, since every lane of a tile
    computes the function. Few values a lane suit every length: `tanh` of 10,000 values takes the M5 Ultra 4.1 us,
    where 32 a lane in fewer blocks took 18.3. It is cached by the target's class, which hashes by identity where a
    target hashes its fields: on loki's Zen 2 the key takes 0.14 us of each call, where the vendor checks and a key of
    three ints took 0.28.
    """
    if not issubclass(target, (Apple, NV)):
        return 0, None
    run = min(RUN, max(SHORTEST, 1 << (length - 1).bit_length()))
    return run, Blocks(x=ceildiv(length, run), y=1, z=1, threads=min(THREADS, run))


def each[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn, acc: type[A]) -> None:
    """`y[i] = fn(x[i])` for every element, `fn` computed in `acc` and rounded once to the element type.

    `fn` is a kernel or a function of `krn.math`. On an Apple or NVIDIA GPU it runs as tiles (`runs`), which their lanes
    read and write in vector accesses, and elsewhere an element a thread (`elements`)."""
    run, launch = _launch(type(x.device.target), x.shape[0])
    if launch is None:
        elements(x, y, fn, acc)
    else:
        runs(x, y, fn, acc, run, launch=launch)
