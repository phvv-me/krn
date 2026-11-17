"""A contiguous device view and a transposed device view pass through one kernel on every device `krn.devices()` lists.

The transposed view is read in place with its own strides: its results agree bit for bit with the dense copy of the same
values under reproducibility portable (integers, exact on every target) and are exact under native (integer-valued
float32 sums are exact on every target). `explain()` records the byte strides each view is read with. A launch never
densifies a view: a write through the transposed view lands in the base tensor's storage. Proves the layout clause of
the Tensor contract for transposed device views (#api-views). Strided slices (positive steps) are not covered here.
"""

import re

import numpy as np

import krn
from krn import Matrix, Portable, Reproducibility, configure, items, kernel
from krn import types as T


@kernel
def add_same_i32(a: Matrix[T.i32], b: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    for i, j in items(a):
        out[i, j] = a[i, j] + b[i, j]


@kernel
def add_same_f32(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i, j in items(a):
        out[i, j] = a[i, j] + b[i, j]


@kernel
def copy_into(src: Matrix[T.i32], dst: Matrix[T.i32]) -> None:
    for i, j in items(src):
        dst[i, j] = src[i, j]


def stride_row(decisions: tuple[tuple[str, str, str], ...], name: str) -> str:
    """The strides row of the argument `name`, which explain() records once per device tensor argument."""
    (row,) = [row for row in decisions if row[0] == "strides" and row[1].startswith(f"{name}:")]
    return row[1]


STRIDES = re.compile(r"(\w+): byte strides \(([\d, ]+)\), offset (\d+)")


def assert_strides(row: str, name: str, strides: tuple[int, ...]) -> None:
    """The byte strides and offset of `name` in its strides row, compared as values. The row may also describe the
    layout, so only the presence of that description is checked, not its text."""
    match = STRIDES.match(row)
    assert match is not None and match.group(1) == name, row
    assert tuple(int(value) for value in match.group(2).split(", ")) == strides, row
    assert match.group(3) == "0", row
    assert "layout axis order" in row, row


def test_a_transposed_view_agrees_bitwise_with_its_dense_copy_under_portable_on_every_device() -> None:
    rng = np.random.default_rng(3)
    other = rng.integers(-4, 5, size=(5, 7)).astype(np.int32)
    base_values = rng.integers(-4, 5, size=(7, 5)).astype(np.int32)
    for device in krn.devices():
        portable = Portable(targets=(device.target.arch,), dtypes=(T.f32,))
        with configure(reproducibility=Reproducibility.PORTABLE, portable=portable):
            base = krn.tensor(base_values, device=device)
            view, dense = base.T, base.T.copy()
            out_view, out_dense = (
                krn.empty((5, 7), dtype=T.i32, device=device),
                krn.empty((5, 7), dtype=T.i32, device=device),
            )
            add_same_i32[device](krn.tensor(other, device=device), view, out_view)
            add_same_i32[device](krn.tensor(other, device=device), dense, out_dense)
        np.testing.assert_array_equal(out_view.numpy(), out_dense.numpy(), err_msg=f"portable on {device}")
        np.testing.assert_array_equal(out_view.numpy(), other + base_values.T, err_msg=f"expected on {device}")


def test_a_transposed_view_is_exact_under_native_on_every_device() -> None:
    rng = np.random.default_rng(5)
    other = rng.integers(-4, 5, size=(5, 7)).astype(np.float32)
    base_values = rng.integers(-4, 5, size=(7, 5)).astype(np.float32)
    for device in krn.devices():
        with configure(reproducibility=Reproducibility.NATIVE):
            base = krn.tensor(base_values, device=device)
            out = krn.empty((5, 7), dtype=T.f32, device=device)
            add_same_f32[device](krn.tensor(other, device=device), base.T, out)
        np.testing.assert_array_equal(out.numpy(), other + base_values.T, err_msg=f"native on {device}")


def test_explain_records_the_byte_strides_each_view_is_read_with_on_every_device() -> None:
    rng = np.random.default_rng(7)
    other = rng.integers(-4, 5, size=(5, 7)).astype(np.int32)
    base_values = rng.integers(-4, 5, size=(7, 5)).astype(np.int32)
    for device in krn.devices():
        base = krn.tensor(base_values, device=device)
        out = krn.empty((5, 7), dtype=T.i32, device=device)
        decisions = add_same_i32.explain(krn.tensor(other, device=device), base.T, out).decisions
        assert_strides(stride_row(decisions, "a"), "a", (28, 4))
        assert_strides(stride_row(decisions, "b"), "b", (4, 20))
        assert_strides(stride_row(decisions, "out"), "out", (28, 4))


def test_a_launch_writes_through_a_transposed_view_into_the_base_storage_on_every_device() -> None:
    rng = np.random.default_rng(11)
    src_values = rng.integers(-9, 10, size=(5, 7)).astype(np.int32)
    for device in krn.devices():
        base = krn.tensor(np.zeros((7, 5), np.int32), device=device)
        copy_into[device](krn.tensor(src_values, device=device), base.T)
        np.testing.assert_array_equal(base.numpy(), src_values.T, err_msg=f"write-through on {device}")
