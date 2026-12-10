import numpy as np

import krn
from krn import Items
from krn.data import columns as C

from ..helpers.placed import placed

ROWS = 77


def values_with_nulls(seed: int, rows: int) -> list[int | None]:
    rng = np.random.default_rng(seed)
    return [None if rng.random() < 0.25 else int(v) for v in rng.integers(-50, 50, rows)]


def test_validity_and_null_flags_report_each_row_on_every_device() -> None:
    values = values_with_nulls(0, ROWS)
    for device in krn.devices():
        with device:
            src = placed(device, C.column_arrays(values, np.int32))
            flags, nulls = placed(device, C.new_column(ROWS, np.uint32)), placed(device, C.new_column(ROWS, np.uint8))
            C.valid_flags(src, flags, launch=Items(ROWS))
            C.null_flags(src, nulls, launch=Items(ROWS))
            assert C.column_values(flags) == [int(v is not None) for v in values]
            assert C.column_values(nulls) == [int(v is None) for v in values]


def test_gathers_take_the_listed_rows_and_null_the_missing_ones_on_every_device() -> None:
    values = values_with_nulls(1, 40)
    index = np.array([0, 39, -1, 40, 7, 7, 25, -5, 3, 12], np.int64)
    for device in krn.devices():
        with device:
            src = placed(device, C.column_arrays(values, np.int32))
            out = placed(device, C.new_column(len(index), np.int32))
            C.gather_values(src, index, out, launch=Items(len(index)))
            expected = [values[j] if 0 <= j < len(values) else None for j in index.tolist()]
            assert C.column_values(out) == expected


def test_scatters_place_each_row_at_its_index_on_every_device() -> None:
    values = values_with_nulls(2, 31)
    target = np.random.default_rng(3).permutation(31).astype(np.int32)
    expected: list[int | None] = [None] * 31
    for i, j in enumerate(target.tolist()):
        expected[j] = values[i]
    for device in krn.devices():
        with device:
            src = placed(device, C.column_arrays(values, np.int32))
            out = placed(device, C.new_column(31, np.int32))
            C.scatter_values(src, target, out, launch=Items(31))
            assert C.column_values(out) == expected


def test_range_copies_move_values_and_validity_on_every_device() -> None:
    values = values_with_nulls(4, 50)
    expected: list[int | None] = [None] * 40
    expected[5:25] = values[10:30]
    for device in krn.devices():
        with device:
            src = placed(device, C.column_arrays(values, np.int32))
            out = placed(device, C.new_column(40, np.int32))
            C.copy_range(src, out, 10, 5, 20, launch=Items(20))
            assert C.column_values(out) == expected


def test_strided_folds_and_counts_reduce_only_the_valid_rows_of_each_group_on_every_device() -> None:
    values = values_with_nulls(5, 53)
    groups = 4
    members = [[v for v in values[j::groups] if v is not None] for j in range(groups)]
    want = {
        "sum": [sum(m) if m else None for m in members],
        "min": [min(m) if m else None for m in members],
        "max": [max(m) if m else None for m in members],
        "count": [len(m) if m else None for m in members],
    }
    for device in krn.devices():
        with device:
            src = placed(device, C.column_arrays(values, np.int32))
            totals, lows = (
                placed(device, C.new_column(groups, np.int64)),
                placed(device, C.new_column(groups, np.int32)),
            )
            highs, counts = (
                placed(device, C.new_column(groups, np.int32)),
                placed(device, C.new_column(groups, np.uint64)),
            )
            C.fold_sum(src, totals, launch=Items(groups))
            C.fold_min(src, lows, launch=Items(groups))
            C.fold_max(src, highs, launch=Items(groups))
            C.fold_count(src, counts, launch=Items(groups))
            got = {
                "sum": C.column_values(totals),
                "min": C.column_values(lows),
                "max": C.column_values(highs),
                "count": C.column_values(counts),
            }
            assert got == want


def test_first_equal_finds_the_first_matching_row_of_each_group_on_every_device() -> None:
    values = values_with_nulls(6, 60)
    groups = 5
    target = np.array([7], np.int32)
    expected = []
    for j in range(groups):
        hits = [i for i in range(j, len(values), groups) if values[i] == 7]
        expected.append(hits[0] if hits else None)
    for device in krn.devices():
        with device:
            src = placed(device, C.column_arrays(values, np.int32))
            out = placed(device, C.new_column(groups, np.int64))
            C.first_equal(src, target, out, launch=Items(groups))
            assert C.column_values(out) == expected


def test_selected_rows_list_the_rows_whose_value_is_nonzero_on_every_device() -> None:
    values = values_with_nulls(7, 90)
    expected = [i for i, v in enumerate(values) if v not in (None, 0)]
    for device in krn.devices():
        with device:
            mask = placed(device, C.column_arrays(values, np.int32))
            flags = placed(device, C.new_column(90, np.uint32))
            C.selected_flags(mask, flags, launch=Items(90))
            offsets = C.offsets_array(flags.values.numpy()[:90].astype(np.int64))
            index = C.empty(len(expected), np.int32)
            C.selected_rows(flags, offsets, index, launch=Items(90))
            assert index[: len(expected)].tolist() == expected


def test_replace_nulls_fills_each_null_row_on_every_device() -> None:
    values = values_with_nulls(8, 45)
    fill = np.array([-1], np.int32)
    for device in krn.devices():
        with device:
            src = placed(device, C.column_arrays(values, np.int32))
            out = placed(device, C.new_column(45, np.int32))
            C.replace_nulls(src, fill, out, launch=Items(45))
            assert C.column_values(out) == [-1 if v is None else v for v in values]
