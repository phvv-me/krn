import re

import ml_dtypes
import numpy as np
import pytest

import krn
from krn.errors import TargetError
from krn.la.sparse import N1M2, N2M4, NM

M, K = 64, 256
HOSTS = {
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "s8": np.int8,
    "u8": np.uint8,
    "e4m3": ml_dtypes.float8_e4m3fn,
    "e5m2": ml_dtypes.float8_e5m2,
}


def integers(seed: int, shape: tuple[int, int]) -> np.ndarray:
    """Integers from -3 to 3: products and sums stay exact, and ties in magnitude are frequent."""
    return np.random.default_rng(seed).integers(-3, 4, size=shape).astype(np.float32)


def reference_prune(dense: np.ndarray) -> np.ndarray:
    """Each group of four keeps its two largest magnitudes, ties to the earlier entry, and zeroes the other two."""
    pruned = np.zeros_like(dense)
    for row in range(dense.shape[0]):
        for start in range(0, dense.shape[1], 4):
            group = dense[row, start : start + 4]
            for position in sorted(range(4), key=lambda j: (-abs(group[j]), j))[:2]:
                pruned[row, start + position] = group[position]
    return pruned


def test_a_matrix_that_holds_the_pattern_round_trips_through_from_dense_on_every_device() -> None:
    dense = reference_prune(integers(11, (M, K)))
    dense[np.random.default_rng(12).random((M, K)) < 0.3] = 0
    for device in krn.devices():
        for name, host in HOSTS.items():
            operand = np.abs(dense) if host is np.uint8 else dense
            sparse = NM.from_dense(krn.tensor(operand.astype(host), device=device), N2M4)
            np.testing.assert_array_equal(
                sparse.to_dense().astype(np.float64),
                operand.astype(np.float64),
                err_msg=f"{name} on {device.target.arch}",
            )


def test_prune_keeps_the_largest_magnitudes_with_ties_to_the_earlier_entry_on_every_device() -> None:
    dense = integers(21, (M, K))
    want = reference_prune(dense).astype(np.float64)
    for device in krn.devices():
        for name in ("f16", "s8"):
            got = NM.prune(krn.tensor(dense.astype(HOSTS[name]), device=device), N2M4).to_dense()
            np.testing.assert_array_equal(got.astype(np.float64), want, err_msg=f"{name} on {device.target.arch}")


def test_a_group_with_three_nonzero_entries_is_refused_by_name_wherever_it_sits_on_every_device() -> None:
    base = reference_prune(integers(31, (M, K)))
    for device in krn.devices():
        for row, group in ((0, 0), (37, K // 8), (M - 1, K // 4 - 1)):
            dense = base.copy()
            start = 4 * group
            dense[row, start : start + 4] = [1, 2, 3, 0]
            message = f"row {row} has 3 nonzero entries in columns {start} to {start + 3}"
            with pytest.raises(ValueError, match=re.escape(message)):
                NM.from_dense(krn.tensor(dense.astype(np.float16), device=device), N2M4)


def test_a_column_count_that_holds_no_whole_group_is_refused_by_name_on_every_device() -> None:
    dense = integers(41, (M, K - 2))
    for device in krn.devices():
        with pytest.raises(ValueError, match="multiple of 4"):
            NM.from_dense(krn.tensor(dense.astype(np.float16), device=device), N2M4)


def test_the_one_to_two_pattern_is_refused_by_name_for_float16_on_every_device() -> None:
    dense = integers(51, (M, K)).astype(np.float16)
    for device in krn.devices():
        with pytest.raises(TargetError, match="1:2"):
            NM.prune(krn.tensor(dense, device=device), N1M2)


def test_the_two_of_four_pattern_is_refused_by_name_for_float32_on_every_device() -> None:
    dense = integers(61, (M, K)).astype(np.float32)
    for device in krn.devices():
        with pytest.raises(TargetError, match="2:4"):
            NM.prune(krn.tensor(dense, device=device), N2M4)
