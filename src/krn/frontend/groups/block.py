from typing import overload

from ...types.numbers.integer import i32, u1, u32
from ...types.numbers.scalar import Scalar
from ..declarations import intercepted_by_capture
from ..scopes import Dim3


def index() -> Dim3:
    """Coordinates of this block inside the grid."""
    intercepted_by_capture("block.index")


def dim() -> Dim3:
    """Threads per axis of this block."""
    intercepted_by_capture("block.dim")


def num_threads() -> u32:
    """Number of threads over all three axes."""
    intercepted_by_capture("block.num_threads")


def thread_rank() -> u32:
    """Linear rank inside the block, with x varying fastest."""
    intercepted_by_capture("block.thread_rank")


@overload
def tile(size: int, /) -> slice: ...
@overload
def tile(rows: int, cols: int, /) -> tuple[slice, slice]: ...
def tile(*sizes: int) -> slice | tuple[slice, slice]:
    """The tile of the output this block owns: `rows, cols = block.tile(bm, bn)` (rows from y, columns from x)."""
    intercepted_by_capture("block.tile")


def sync() -> None:
    """A barrier for every thread of the block. All of them must reach it, or the behavior is undefined."""
    intercepted_by_capture("block.sync")


def count(predicate: u1 | bool) -> u32:
    """A barrier that returns how many threads of the block have `predicate` true."""
    intercepted_by_capture("block.count")


def all(predicate: u1 | bool) -> bool:
    """A barrier that returns whether `predicate` is true for every thread of the block."""
    intercepted_by_capture("block.all")


def any(predicate: u1 | bool) -> bool:
    """A barrier that returns whether `predicate` is true for at least one thread of the block."""
    intercepted_by_capture("block.any")


@overload
def sum(x: u1 | bool) -> i32: ...
@overload
def sum[T: Scalar](x: T) -> T: ...
def sum[T: Scalar](x: T | u1 | bool) -> T | i32:
    """Block-wide reduction, written once as warp reductions plus shared memory. A sum of flags counts them, in i32."""
    intercepted_by_capture("block.sum")
