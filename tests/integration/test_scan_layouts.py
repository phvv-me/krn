"""Inclusive and exclusive scans of `Tensor.cumsum` at the shared sizes 1, 2, 3, 97, 255, 256, 257, 1023, 1024 and
1025, on every device `krn.devices()` lists, in four layouts of the scanned vector: contiguous, a transposed column,
stride 2 and offset by 1. A strided host view is copied on upload (device tensors take no step slice), so the device
scans the values in order, and a padding value that a view must not read would show in the output. Integers are exact
at 32 bits, wrap included. Float32 scans take small integers, so every partial sum is below 2**24 and exact. A
transposed view and a broadcast row are scanned as device views of a rank-2 tensor."""

import numpy as np
import pytest

import krn

SIZES = (1, 2, 3, 97, 255, 256, 257, 1023, 1024, 1025)
LAYOUTS = ("contiguous", "transposed column", "stride 2", "offset 1")
PAD = 7777  # a value no view may read: it would show in the output if a scan or a copy read past the view


def laid_out(values: np.ndarray, layout: str) -> np.ndarray:
    """`values` as a host view of the named layout: a view whose elements are `values` in order."""
    match layout:
        case "contiguous":
            return values.copy()
        case "transposed column":
            matrix = np.full((3, values.size), PAD, values.dtype)
            matrix[1] = values
            return matrix.T[:, 1]
        case "stride 2":
            buffer = np.full(2 * values.size, PAD, values.dtype)
            buffer[::2] = values
            return buffer[::2]
        case "offset 1":
            buffer = np.full(values.size + 1, PAD, values.dtype)
            buffer[1:] = values
            return buffer[1:]
        case _:
            raise ValueError(layout)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_integer_scans_wrap_exactly_at_the_shared_sizes_on_every_device(layout: str) -> None:
    rng = np.random.default_rng(201)
    for n in SIZES:
        values = rng.integers(-(2**31), 2**31, n, dtype=np.int64).astype(np.int32)
        inclusive = np.cumsum(values, dtype=np.int32)
        for device in krn.devices():
            x = krn.tensor(laid_out(values, layout), device=device)
            assert np.array_equal(x.cumsum(axis=0).numpy(), inclusive), (device.target.arch, layout, n)
            assert np.array_equal(x.cumsum(axis=0, exclusive=True).numpy(), inclusive - values), (device.target.arch, n)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_float32_scans_of_small_integers_are_exact_at_the_shared_sizes_on_every_device(layout: str) -> None:
    rng = np.random.default_rng(203)
    for n in SIZES:
        values = rng.integers(-4, 5, n).astype(np.float32)  # every partial sum has magnitude below 2**24: exact
        inclusive = np.cumsum(values.astype(np.float64)).astype(np.float32)
        for device in krn.devices():
            x = krn.tensor(laid_out(values, layout), device=device)
            assert np.array_equal(x.cumsum(axis=0).numpy(), inclusive), (device.target.arch, layout, n)
            assert np.array_equal(x.cumsum(axis=0, exclusive=True).numpy(), inclusive - values), (device.target.arch, n)


@pytest.mark.parametrize("n", SIZES)
def test_scans_of_a_transposed_view_and_a_broadcast_row_are_exact_on_every_device(n: int) -> None:
    rng = np.random.default_rng(205 + n)
    a = rng.integers(-(2**31), 2**31, (3, n), dtype=np.int64).astype(np.int32)
    row = np.broadcast_to(a[1], (3, n))
    for device in krn.devices():
        view = krn.tensor(a, device=device).transpose(1, 0)  # (n, 3): a view of the device tensor
        along_n = np.cumsum(a.T, axis=0, dtype=np.int32)
        assert np.array_equal(view.cumsum(axis=0).numpy(), along_n), (device.target.arch, n)
        assert np.array_equal(view.cumsum(axis=0, exclusive=True).numpy(), along_n - a.T), (device.target.arch, n)
        across = np.cumsum(a.T, axis=1, dtype=np.int32)
        assert np.array_equal(view.cumsum(axis=1).numpy(), across), (device.target.arch, n)
        broadcast = np.cumsum(row, axis=1, dtype=np.int32)
        assert np.array_equal(krn.tensor(row, device=device).cumsum(axis=1).numpy(), broadcast), (device.target.arch, n)
