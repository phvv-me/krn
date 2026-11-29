from functools import cache

from .. import Tiles, Vector, block, items, kernel
from .. import types as T
from ..facts.targets import Apple

RUN = 4096


@kernel
def elements[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn, acc: type[A]) -> None:
    """`y[i] = fn(x[i])`, an element a thread."""
    for i in items(x.shape[0]):
        element = x[i]
        y[i] = fn(element.to(acc)).to(element.dtype)


@kernel
def runs[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn, acc: type[A]) -> None:
    """`y = fn(x)` over one run of `RUN` elements a block, a tile its lanes read and write in vector accesses."""
    cols = block.tile(RUN)
    y[cols] = fn(x[cols].to(acc)).to(x.dtype)


@cache
def _launch(length: int) -> Tiles:
    return Tiles((length,), (RUN,))


def each[E: T.Scalar, A: T.fp](x: Vector[E], y: Vector[E], fn, acc: type[A]) -> None:
    """`y[i] = fn(x[i])` for every element, `fn` computed in `acc` and rounded once to the element type; `fn` is a
    kernel or a function of `krn.math`. On an Apple GPU it runs as tiles (`runs`), which move 16-bit elements at the
    rate of the vendor's graph where an element a thread ran a third slower (measured on the M4 Pro, 2026-11-29);
    elsewhere an element a thread (`elements`), which is as fast on an NVIDIA device for a light function and faster
    for a heavy one."""
    if isinstance(x.device.target, Apple):
        runs(x, y, fn, acc, launch=_launch(x.shape[0]))
    else:
        elements(x, y, fn, acc)
