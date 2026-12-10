"""
Scatter-adding float32 values into one cell gives different bits in different orders, so a float atomic is not
repeatable

The four values 1e8, 1, -1e8 and 1 hold the same multiset in any order, but a float32 accumulator at 1e8 has a spacing
of 8: in the order 1e8, 1, -1e8, 1 the first 1 is absorbed and the sum is 1, while in the order 1e8, -1e8, 1, 1 both
ones survive and the sum is 2. One thread adds them in the order it is given, so the two permutations give different
bits and the difference is the order, not the device. A NumPy reference that sums each cell in canonical order (sorted
by value bits) is the same for both permutations. Under REPEATABLE the float atomic is refused by name before any write,
while the same scatter of integers is exact in any order and is allowed.

Milestone: 2
Topics: atomics, scatter, order dependence, repeatable refusals, canonical references
Needs: 220_numerics_total_into_a_one_element_vector
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import Items, Reproducibility, atomic, configure, grid, kernel
from krn.errors import TargetError

log = logging.getLogger("237_numerics_scatter_order_decides_float_bits")
VALUES = np.array([1e8, 1.0, -1e8, 1.0], np.float32)
ORDERS = (VALUES, VALUES[[0, 2, 1, 3]])


@kernel
def scatter_in_order(values, out) -> None:
    if grid.thread_rank() == 0:
        for k in range(values.shape[0]):
            atomic.add(out, 0, values[k])


@kernel
def scatter_integers_in_order(values, out) -> None:
    if grid.thread_rank() == 0:
        for k in range(values.shape[0]):
            atomic.add(out, 0, values[k])


def canonical_sum(values: np.ndarray) -> np.float32:
    """The sum in order of value bits, which does not depend on the order the values arrive in."""
    total = np.float32(0.0)
    for value in sorted(values.tolist(), key=lambda v: np.float32(v).view(np.uint32)):
        total = np.float32(total + np.float32(value))
    return total


def refused(level: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise TargetError whose message holds `fragment`."""
    try:
        launch()
    except TargetError as error:
        assert fragment in str(error), str(error)
        log.info("%s refused under REPEATABLE: %s", level, fragment)
    else:
        raise AssertionError("expected TargetError for the float atomic")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        sums = []
        for values in ORDERS:
            out = np.zeros(1, np.float32)
            scatter_in_order(values, out, launch=Items(1))
            sums.append(out[0])
        assert sums == [1.0, 2.0], sums
        log.info("%s the two orders of the same four values scatter to %s and %s", level, sums[0], sums[1])

        canonical = {canonical_sum(values) for values in ORDERS}
        assert len(canonical) == 1, canonical
        log.info("%s the canonical-order sum is %s for both orders", level, canonical.pop())

        integers = np.array([7, 1, 2, 3], np.uint32)
        counted = np.zeros(1, np.uint32)
        scatter_integers_in_order(integers[[2, 0, 3, 1]], counted, launch=Items(1))
        assert counted[0] == integers.sum(), counted
        log.info("%s the integer scatter is exact in any order: %s", level, counted[0])

        with configure(reproducibility=Reproducibility.REPEATABLE):
            out = np.zeros(1, np.float32)
            refused(
                level,
                "atomic.add on f32",
                lambda: scatter_in_order(VALUES, out, launch=Items(1)),
            )
        assert out[0] == 0.0, "a refused scatter wrote its output"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
