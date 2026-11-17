"""Device functions and operators as values: a conditional whose test is a capture-time constant selects one, and a
runtime test that would select between two device functions is refused by name."""

from krn import Vector, cg, grid, kernel
from krn import types as T


@kernel
def by_constant(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    operator = cg.times if 1 != 0 else cg.plus
    out[i] = group.inclusive_scan(x[i], operator)


@kernel
def by_runtime(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    group = cg.this_thread_block()
    i = grid.thread_rank()
    operator = cg.times if x[i] != 0 else cg.plus
    out[i] = group.inclusive_scan(x[i], operator)
