"""Tile reductions on every device `krn.devices()` lists, exact against NumPy on integers. A tensor reduction is a tile
kernel: its lanes combine partial sums through shared memory and warp shuffles, so this file is a target of the CPU
phase split. Each case is refused by name until the host runs those phases."""

import numpy as np

import krn

ROWS, COLUMNS = 37, 129


def test_a_sum_over_every_element_is_exact_on_every_device() -> None:
    x = np.random.default_rng(13).integers(-500, 500, (ROWS, COLUMNS)).astype(np.int32)
    for device in krn.devices():
        np.testing.assert_array_equal(
            krn.tensor(x, device=device).sum().numpy(), x.sum(dtype=np.int32), err_msg=str(device.target.arch)
        )


def test_a_sum_along_each_column_is_exact_on_every_device() -> None:
    x = np.random.default_rng(14).integers(-500, 500, (ROWS, COLUMNS)).astype(np.int32)
    for device in krn.devices():
        np.testing.assert_array_equal(
            krn.tensor(x, device=device).sum(axis=0).numpy(),
            x.sum(axis=0, dtype=np.int32),
            err_msg=str(device.target.arch),
        )


def test_a_maximum_and_minimum_are_exact_on_every_device() -> None:
    x = np.random.default_rng(15).integers(-(10**6), 10**6, (ROWS, COLUMNS)).astype(np.int32)
    for device in krn.devices():
        tensor = krn.tensor(x, device=device)
        assert tensor.max().numpy() == x.max() and tensor.min().numpy() == x.min(), str(device.target.arch)
