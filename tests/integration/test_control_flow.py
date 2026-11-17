"""Control flow in kernels on every device `krn.devices()` lists: a while loop with a branch, and a for loop that
breaks at its first hit. Each result is checked against the same loop run in Python."""

import numpy as np

import krn
from krn import Items, Vector, grid, items, kernel
from krn import types as T


@kernel
def collatz_steps(n: Vector[T.u32], steps: Vector[T.u32]) -> None:
    for i in items(n.shape[0]):
        value = n[i]
        count = T.u32(0)
        while value != 1 and count < 1000:
            value = value // 2 if value % 2 == 0 else 3 * value + 1
            count += 1
        steps[i] = count


@kernel
def first_divisor(x: Vector[T.u32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        found = T.i32(-1)
        for k in range(1, 9):
            if x[i] % k == 0:
                found = T.i32(k)
                break
        out[i] = found


def collatz_reference(n: int) -> int:
    count = 0
    while n != 1 and count < 1000:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        count += 1
    return count


def first_divisor_reference(n: int) -> int:
    return next((k for k in range(1, 9) if n % k == 0), -1)


def test_a_while_loop_with_a_branch_counts_its_steps_like_python_on_every_device() -> None:
    n = np.arange(1, 1001, dtype=np.uint32)
    want = [collatz_reference(int(v)) for v in n]
    for device in krn.devices():
        steps = np.zeros(n.size, np.uint32)
        collatz_steps[device](n, steps, launch=Items(n.size))
        np.testing.assert_array_equal(steps, want)


def test_a_for_loop_that_breaks_at_its_first_hit_matches_python_on_every_device() -> None:
    x = np.random.default_rng(11).integers(1, 10_000, 500, dtype=np.uint32)
    want = [first_divisor_reference(int(v)) for v in x]
    for device in krn.devices():
        out = np.zeros(x.size, np.int32)
        first_divisor[device](x, out, launch=Items(x.size))
        np.testing.assert_array_equal(out, want)
