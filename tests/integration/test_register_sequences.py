import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T

WEIGHTS = (3, 5, 7, 11)


@kernel
def weighted(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    """A module tuple of numbers is a register sequence of constants, which the loop walks at capture."""
    for i in items(x):
        total = T.u32(0)
        for k, weight in enumerate(WEIGHTS):
            total += weight * (x[i] + k)
        out[i] = total


@kernel
def fibonacci(steps: Vector[T.u32], out: Vector[T.u32]) -> None:
    """A pair carried through a runtime loop: each pass reads the pair the last one left."""
    for i in items(steps):
        pair = [T.u32(0), T.u32(1)]
        for _ in range(steps[i]):
            pair = [pair[1], pair[0] + pair[1]]
        out[i] = pair[0]


@kernel
def rolled(steps: Vector[T.u32], out: Vector[T.u32]) -> None:
    """A window that drops its first item and appends one made from it, each new item read from the old."""
    for i in items(steps):
        window = [T.u32(1), T.u32(2), T.u32(3)]
        for _ in range(steps[i]):
            window = [*window[1:], window[0] * 2 + window[2]]
        out[i] = window[0] + 10 * window[1] + 100 * window[2]


@kernel
def swapped(flags: Vector[T.u32], out: Vector[T.u32]) -> None:
    """A rebinding in a runtime branch: the pair is swapped where the flag is set."""
    for i in items(flags):
        pair = [T.u32(4), T.u32(9)]
        if flags[i] > 0:
            pair = [pair[1], pair[0]]
        out[i] = 10 * pair[0] + pair[1]


def _fibonacci(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, (a + b) & 0xFFFFFFFF
    return a


def _rolled(n: int) -> int:
    window = [1, 2, 3]
    for _ in range(n):
        window = [*window[1:], (window[0] * 2 + window[2]) & 0xFFFFFFFF]
    return (window[0] + 10 * window[1] + 100 * window[2]) & 0xFFFFFFFF


def test_a_module_tuple_is_a_sequence_of_constants_on_every_device() -> None:
    x = np.arange(5, dtype=np.uint32)
    want = [sum(w * (v + k) for k, w in enumerate(WEIGHTS)) for v in range(5)]
    for device in krn.devices():
        with device:
            out = np.zeros_like(x)
            weighted(x, out)
            np.testing.assert_array_equal(out, want, err_msg=str(device))


def test_a_sequence_rebound_by_a_runtime_loop_carries_its_values_on_every_device() -> None:
    steps = np.array([0, 1, 2, 5, 10, 40], np.uint32)
    for device in krn.devices():
        with device:
            for run, oracle in ((fibonacci, _fibonacci), (rolled, _rolled)):
                out = np.zeros_like(steps)
                run(steps, out)
                np.testing.assert_array_equal(out, [oracle(int(n)) for n in steps], err_msg=f"{run.name} on {device}")


def test_a_sequence_rebound_in_a_runtime_branch_takes_the_path_that_ran_on_every_device() -> None:
    flags = np.array([0, 1, 1, 0], np.uint32)
    for device in krn.devices():
        with device:
            out = np.zeros_like(flags)
            swapped(flags, out)
            np.testing.assert_array_equal(out, [49, 94, 94, 49], err_msg=str(device))
