"""Sorting 777 float32 values by a total order, with three implementations that agree index for index

The order places -NaN below -inf, -0.0 below +0.0, and +NaN above +inf, and equal values keep their positions, lowest
first. krn sorts the keys of one block with a bitonic network on the device, and the values reach that order through
their bit patterns: the device sorts unsigned keys, and the map from a float to its key is the one line of
`float32_keys`. NumPy's stable argsort and, where torch is installed, torch's stable sort of the same keys must give
the same indices, and the top-k is the first k of the descending order. The row is ragged (777 elements of a
1024-thread block), and it holds the special values in every position.

Milestone: 4
Topics: sorting, argsort, top-k, total order, NaN and signed zero, stable ties, a block-wide network
Needs: 430_threads_reduce_and_scan_with_cooperative_groups
"""

import logging

import numpy as np

import krn
from krn import Blocks
from krn.frontend.sort import BLOCK, bitonic_order

try:
    import torch
except ImportError:
    torch = None  # the torch column is skipped where torch is not installed, as on the card environments

log = logging.getLogger("480_threads_sort_floats_with_a_total_order")
N = 777
K = 5
SPECIAL = np.array(
    [np.inf, -np.inf, np.nan, -np.nan, -0.0, 0.0, 1.0, -1.0, np.float32(2**-149), -(2**-149)],
    np.float32,
)


def float32_keys(values: np.ndarray) -> np.ndarray:
    """The total order of float32 as unsigned keys: a negative flips every bit, a positive sets the sign bit."""
    bits = np.ascontiguousarray(values, np.float32).view(np.uint32)
    negative = (bits >> np.uint32(31)) == 1
    return np.where(negative, bits ^ np.uint32(0xFFFFFFFF), bits | np.uint32(0x80000000)).astype(np.uint32)


def float32_values(keys: np.ndarray) -> np.ndarray:
    """The inverse of `float32_keys`: the bits of each key, read back as float32."""
    bits = np.where((keys >> np.uint32(31)) == 1, keys ^ np.uint32(0x80000000), ~keys).astype(np.uint32)
    return bits.view(np.float32)


def torch_indices(keys: np.ndarray, descending: bool) -> np.ndarray | None:
    """torch's stable sort of the keys as indices, or None where torch is not installed."""
    if torch is None:
        return None
    sorted_keys = torch.from_numpy(keys.astype(np.int64))
    return torch.sort(sorted_keys, descending=descending, stable=True).indices.numpy().astype(np.uint32)


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(480)
    values = rng.standard_normal(N).astype(np.float32)
    values[rng.choice(N, SPECIAL.size * 3, replace=False)] = np.tile(SPECIAL, 3)
    keys = float32_keys(values)

    order = np.zeros(N, np.uint32)
    sorted_keys = np.zeros(N, np.uint32)
    bitonic_order[device](keys, sorted_keys, order, 0, launch=Blocks(1, threads=BLOCK))

    numpy_order = np.argsort(keys, kind="stable").astype(np.uint32)
    assert np.array_equal(order, numpy_order), "krn and numpy disagree"
    torch_order = torch_indices(keys, descending=False)
    if torch_order is None:
        log.info("torch column skipped: torch is not installed in this environment")
    else:
        assert np.array_equal(order, torch_order), "krn and torch disagree"
    assert np.array_equal(sorted_keys, keys[order]), "the device's gathered keys are the keys in that order"
    compared = "numpy" if torch_order is None else "numpy and torch"
    log.info("%s %d values, %d of them special: krn and %s agree on all %d indices", level, N, 30, compared, N)

    sorted_values = float32_values(sorted_keys)
    head = [f"{v!r}" for v in sorted_values[:4]]
    tail = [f"{v!r}" for v in sorted_values[-4:]]
    log.info("first %s, last %s", head, tail)
    assert np.isnan(sorted_values[-1]) and not np.signbit(sorted_values[-1]), "the +NaN values come last"
    assert np.isnan(sorted_values[0]) and np.signbit(sorted_values[0]), "the -NaN values come first"

    top = np.zeros(N, np.uint32)
    top_sorted = np.zeros(N, np.uint32)
    bitonic_order[device](keys, top_sorted, top, 1, launch=Blocks(1, threads=BLOCK))
    torch_descending = torch_indices(keys, descending=True)
    if torch_descending is not None:
        assert np.array_equal(top[:K], torch_descending[:K]), "the top-k of the descending order"
    log.info("%s top-%d by the descending total order: indices %s", level, K, top[:K].tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
