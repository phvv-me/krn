"""Two totals returned as one tuple: each is a one-element vector that `.item()` reads as an exact Python integer

A kernel returns arrays, so a scalar total is a one-element vector, and a tuple returns each total as its own array.
The kernel `sum_and_count` returns the sum of the values and the count of those above a threshold, each in its own
`full(1, 0)` array. Each `.item()` gives the exact Python integer that NumPy's integer sum and count give, since 5000
values below 2**16 stay within 32 bits. Returning one total under two names is refused at capture, because a returned
array has one name. Not shown: a device scalar that is not a one-element vector, which the return grammar does not
admit yet.

Milestone: 1
Topics: reductions, tuples of totals, full, atomics, item, refusals
Needs: 220_numerics_total_into_a_one_element_vector
"""

import logging

import numpy as np

import krn
from krn import atomic, full, items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("223_numerics_return_tuples_of_one_element_totals")


@kernel
def sum_and_count(x: T.vu32, threshold: T.u32) -> tuple[T.vu32, T.vu32]:
    total = full(1, 0, dtype=T.u32)
    count = full(1, 0, dtype=T.u32)
    for i in items(x):
        atomic.add(total, 0, x[i])
        if x[i] > threshold:
            atomic.add(count, 0, 1)
    return total, count


@kernel
def total_twice(x: T.vu32) -> tuple[T.vu32, T.vu32]:
    total = full(1, 0, dtype=T.u32)
    for i in items(x):
        atomic.add(total, 0, x[i])
    return total, total


def main() -> None:
    rng = np.random.default_rng(0)
    values = rng.integers(0, 2**16, 5000, dtype=np.uint32)
    threshold = 40000
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            total, count = sum_and_count(krn.tensor(values), threshold)
            assert total.item() == int(values.sum(dtype=np.uint64)), total.item()
            assert count.item() == int(np.count_nonzero(values > threshold)), count.item()
            log.info(
                "%s sum %d and count %d above %d, as Python integers and numpy give",
                level,
                total.item(),
                count.item(),
                threshold,
            )

    try:
        total_twice(values)
    except CaptureError as error:
        assert "returned more than once" in str(error), str(error)
        log.info("[capture] one total returned under two names is refused: %s", str(error).splitlines()[0])
    else:
        raise AssertionError("one array was returned under two names")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
