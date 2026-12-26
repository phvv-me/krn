import numpy as np

import krn
from krn import Items
from krn.data import columns as C

from ..helpers.placed import placed


def values_with_nulls(seed: int, rows: int) -> list[int | None]:
    rng = np.random.default_rng(seed)
    return [None if rng.random() < 0.25 else int(v) for v in rng.integers(-50, 50, rows)]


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
