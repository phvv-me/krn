"""The krn kernels tags.py measures a device with, each written so that the one feature it probes bounds it."""

from krn import Vector, atomic, block, grid, kernel, math, shared_array, thread, warp
from krn import types as T


@kernel
def touch(out: Vector[T.f32]) -> None:
    if grid.thread_rank() == 0:
        out[0] = 1.0


@kernel
def copy(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i]


@kernel
def lanes(out: Vector[T.u64]) -> None:
    mask = warp.ballot(predicate=True)
    if warp.lane() == 0:
        out[grid.thread_rank() // warp.size()] = mask


@kernel
def fma_chains[E: T.fp](x: Vector[E], out: Vector[E], rounds: int) -> None:
    """Run sixteen independent FMA chains a thread, enough to fill the pipes.

    On the M4 Pro's GPU four chains a thread reached 2.6 TFLOP/s in float32, eight 4.1 and sixteen 5.2 (December 7).
    """
    i = grid.thread_rank()
    chain0 = x[i]
    chain1, chain2, chain3, chain4 = chain0 + E(1), chain0 + E(2), chain0 + E(3), chain0 + E(4)
    chain5, chain6, chain7, chain8 = chain0 + E(5), chain0 + E(6), chain0 + E(7), chain0 - E(1)
    chain9, chain10, chain11, chain12 = chain0 - E(2), chain0 - E(3), chain0 - E(4), chain0 - E(5)
    chain13, chain14, chain15 = chain0 - E(6), chain0 - E(7), chain0 - E(8)
    for _ in range(rounds):
        chain0 = math.fma(chain0, E(0.999), E(0.001))
        chain1 = math.fma(chain1, E(0.999), E(0.001))
        chain2 = math.fma(chain2, E(0.999), E(0.001))
        chain3 = math.fma(chain3, E(0.999), E(0.001))
        chain4 = math.fma(chain4, E(0.999), E(0.001))
        chain5 = math.fma(chain5, E(0.999), E(0.001))
        chain6 = math.fma(chain6, E(0.999), E(0.001))
        chain7 = math.fma(chain7, E(0.999), E(0.001))
        chain8 = math.fma(chain8, E(0.999), E(0.001))
        chain9 = math.fma(chain9, E(0.999), E(0.001))
        chain10 = math.fma(chain10, E(0.999), E(0.001))
        chain11 = math.fma(chain11, E(0.999), E(0.001))
        chain12 = math.fma(chain12, E(0.999), E(0.001))
        chain13 = math.fma(chain13, E(0.999), E(0.001))
        chain14 = math.fma(chain14, E(0.999), E(0.001))
        chain15 = math.fma(chain15, E(0.999), E(0.001))
    first = chain0 + chain1 + chain2 + chain3 + chain4 + chain5 + chain6 + chain7
    out[i] = first + chain8 + chain9 + chain10 + chain11 + chain12 + chain13 + chain14 + chain15


@kernel
def stage(x: Vector[T.f32], out: Vector[T.f32], words: int) -> None:
    """Write one slot a thread of a shared array of `words` floats, then read one far into it.

    The read keeps the whole allocation live. The strided fill `for k in range(slot, words, threads)` would be the
    natural form, but krn's barrier check refuses it as an unordered write after write (docs/leaderboard-bugs.md,
    December 7).
    """
    scratch = shared_array(T.f32, words)
    slot = thread.index().x
    scratch[slot] = x[slot]
    block.sync()
    out[grid.thread_rank()] = scratch[(slot * 7919) % words]


@kernel
def chase(order: Vector[T.i32], out: Vector[T.i32], steps: int) -> None:
    """One thread follows a random cycle through `order`, so each load waits on the one before."""
    j = T.i32(0)
    for _ in range(steps):
        j = order[j]
    out[0] = j


@kernel
def adds[E: T.Scalar](bins: Vector[E], rounds: int) -> None:
    i = grid.thread_rank()
    for r in range(rounds):
        atomic.add(bins, (i + r) % bins.shape[0], E(1))
