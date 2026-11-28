"""`krn.data.columns.apply_boolean_mask` on every device `krn.devices()` lists: the rows whose mask is valid and nonzero
are kept in order, with their source values and nulls, and a null mask row is never kept. The helper allocates its
intermediates on the device of its values, so a launch on any device returns the same rows. The values and the mask on
two devices are refused by name (PlacementError). The launch adapter dispatches each named column kernel to one device
with `Items`."""

import numpy as np
import pytest

import krn
from krn import Items
from krn._devices import PlacementError
from krn.data import columns as C
from krn.runtime.host import Device

from ..helpers.placed import placed

ROWS = 90


def values_with_nulls(seed: int, rows: int) -> list[int | None]:
    rng = np.random.default_rng(seed)
    return [None if rng.random() < 0.25 else int(v) for v in rng.integers(-50, 50, rows)]


def launch_on(device: Device):
    def launch(name: str, rows: int, args: list) -> None:
        getattr(C, name)[device](*args, launch=Items(rows))

    return launch


def test_apply_boolean_mask_keeps_the_valid_nonzero_rows_in_order_with_their_nulls_on_every_device() -> None:
    values = values_with_nulls(11, ROWS)
    mask = [None if i % 5 == 0 else i % 3 for i in range(ROWS)]  # every fifth mask row is null, every third is zero
    expected = [value for value, flag in zip(values, mask, strict=True) if flag not in (None, 0)]
    for device in krn.devices():
        src = placed(device, C.column_arrays(values, np.int32))
        selector = placed(device, C.column_arrays(mask, np.int32))
        out = C.apply_boolean_mask(launch_on(device), src, selector)
        assert C.column_values(out) == expected, device


def test_apply_boolean_mask_refuses_values_and_mask_on_two_devices_by_name() -> None:
    values = values_with_nulls(11, ROWS)
    mask = [None if i % 5 == 0 else i % 3 for i in range(ROWS)]
    default = krn.device()
    for device in krn.devices():
        if device.target.arch == default.target.arch:
            continue
        src = placed(device, C.column_arrays(values, np.int32))
        selector = placed(default, C.column_arrays(mask, np.int32))
        with pytest.raises(PlacementError, match="place both on one device"):
            C.apply_boolean_mask(launch_on(device), src, selector)
