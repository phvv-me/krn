"""The layout class of an array argument on every device `krn.devices()` lists: a transposed view, a strided slice and a
broadcast view each get their own specialization, arrays that differ only in extents of one size class, base alignment
or divisibility share one (the key holds what code generation reads, see `Layout.specialization`, and the size class of
each extent, never the extent), an extent that crosses a size class is planned again, every class computes what NumPy
computes, and a declared `RowMajor`, `ColMajor` or `Aligned[N]` that the argument does not meet is refused by name at
launch, with the explicit way out."""

from typing import Annotated, Literal

import numpy as np
import pytest

import krn
from krn import Aligned, ColMajor, Layout, Matrix, RowMajor, host, items, kernel
from krn import types as T
from krn.errors import LayoutError
from krn.layout import layout_of


@kernel
def copy_rows(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i in items(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = x[i, j]


@kernel
def copy_row_major(x: Annotated[Matrix[T.f32], RowMajor], out: Matrix[T.f32]) -> None:
    for i in items(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = x[i, j]


@kernel
def copy_col_major(x: Annotated[Matrix[T.f32], ColMajor], out: Matrix[T.f32]) -> None:
    for i in items(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = x[i, j]


@kernel
def copy_aligned(x: Annotated[Matrix[T.f32, Literal[4], Literal[4]], Aligned[16]], out: Matrix[T.f32]) -> None:
    for i in items(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = x[i, j]


@kernel
def copy_aligned_32(x: Annotated[Matrix[T.f32], Aligned[32]], out: Matrix[T.f32]) -> None:
    for i in items(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = x[i, j]


def row_major() -> np.ndarray:
    return np.arange(12, dtype=np.float32).reshape(3, 4)


def misaligned() -> np.ndarray:
    """A 4 by 4 view that starts one float32 past a 16-byte boundary, so its base is 4-byte aligned."""
    return np.arange(33, dtype=np.float32)[1:17].reshape(4, 4)


STRUCTURAL = ("row-major 3x4", "transposed 4x3", "strided column slice", "broadcast column")


def classes() -> dict[str, np.ndarray]:
    """One host array per layout class the cache must tell apart, named for the class it takes."""
    base = np.arange(24, dtype=np.float32).reshape(3, 8)
    return {
        "row-major 3x4": row_major(),
        "transposed 4x3": row_major().T,
        "strided column slice": base[:, ::2],
        "broadcast column": np.broadcast_to(np.arange(4, dtype=np.float32).reshape(4, 1), (4, 4)),
        "misaligned 4x4": misaligned(),
        "aligned 4x4": np.arange(16, dtype=np.float32).reshape(4, 4),
        "row-major 3x16": np.arange(48, dtype=np.float32).reshape(3, 16),
    }


def test_layout_of_reads_the_class_of_each_view_on_the_host_and_on_every_device() -> None:
    row = row_major()
    assert layout_of(row) == Layout(
        order=(0, 1),
        unit_axis=1,
        contiguous=True,
        broadcast=(),
        alignment=16,
        extent_divisibility=(1, 4),
        stride_divisibility=(4, 1),
    )
    assert layout_of(row.T) == Layout(
        order=(1, 0),
        unit_axis=0,
        contiguous=True,
        broadcast=(),
        alignment=16,
        extent_divisibility=(4, 1),
        stride_divisibility=(1, 4),
    )
    assert layout_of(classes()["strided column slice"]) == Layout(
        order=(0, 1),
        unit_axis=None,
        contiguous=False,
        broadcast=(),
        alignment=16,
        extent_divisibility=(1, 4),
        stride_divisibility=(4, 1),
    )
    assert layout_of(classes()["broadcast column"]) == Layout(
        order=(0,),
        unit_axis=0,
        contiguous=False,
        broadcast=(1,),
        alignment=16,
        extent_divisibility=(4, 4),
        stride_divisibility=(1, 16),
    )
    assert layout_of(misaligned()).alignment == 4
    for device in krn.devices():
        tensor = krn.tensor(row, device=device)
        assert layout_of(tensor.T) == layout_of(row.T)
        assert layout_of(krn.tensor(misaligned(), device=device)).alignment == 16, "a device copy is allocated aligned"


def specialization(device: host.Device, array: np.ndarray) -> str:
    """The digest of the specialization that a call of `copy_rows` with `array` is cached under on `device`."""
    return copy_rows[device].explain(array, np.zeros(array.shape, np.float32)).cache


def test_each_structural_layout_class_has_its_own_specialization_on_every_device() -> None:
    arrays = classes()
    for device in krn.devices():
        digests = {name: specialization(device, array) for name, array in arrays.items()}
        assert len({digests[name] for name in STRUCTURAL}) == len(STRUCTURAL), digests
        for name in arrays.keys() - set(STRUCTURAL) - {"row-major 3x16"}:  # a longer row may be another size class
            assert digests[name] == digests["row-major 3x4"], f"{name} differs only in alignment or divisibility"


def test_every_layout_class_computes_what_numpy_computes_on_every_device() -> None:
    for device in krn.devices():
        for name, array in classes().items():
            out = krn.tensor(np.zeros(array.shape, np.float32), device=device)
            copy_rows[device](array, out)
            np.testing.assert_array_equal(out.numpy(), array, err_msg=name)


def test_arrays_of_one_structural_class_and_one_size_class_share_one_specialization_on_every_device() -> None:
    """The size class is part of the key and the extent is not (SPEC ruling 11): sizes of one class share one plan."""
    few = [np.zeros(shape, np.float32) for shape in ((3, 4), (5, 8), (7, 2), (3, 5), (6, 6))]  # a thread's work
    group = [np.zeros(shape, np.float32) for shape in ((3, 16), (5, 100), (2, 64))]  # the work of a group's lanes
    for device in krn.devices():
        assert len({specialization(device, array) for array in few}) == 1, "extents and divisibility are not keyed"
        if device.target.group_width > 1:
            assert len({specialization(device, array) for array in group}) == 1, "the extents of a class are not keyed"


def test_a_size_that_crosses_a_class_boundary_gets_a_new_specialization_on_every_device() -> None:
    """A row of a few elements is one thread's work, a longer one a group's, and one of thousands a block's: a target
    whose group is wider than a lane plans each class apart, and a one-lane group has only a thread's work."""
    sizes = [np.zeros(shape, np.float32) for shape in ((3, 4), (3, 16), (3, 4096))]
    for device in krn.devices():
        digests = [specialization(device, array) for array in sizes]
        assert len(set(digests)) == (3 if device.target.group_width > 1 else 1), digests


def test_row_major_refuses_a_transposed_view_by_name_and_accepts_the_copy_the_message_names() -> None:
    row = row_major()
    refusal = r"`x` is declared RowMajor, but its layout is axis order \(1, 0\)"
    for device in krn.devices():
        out = krn.tensor(np.zeros((4, 3), np.float32), device=device)
        with pytest.raises(LayoutError, match=refusal) as error:
            copy_row_major[device](krn.tensor(row, device=device).T, out)
        assert "`x.copy()`" in str(error.value)
        assert layout_of(krn.tensor(row, device=device).T.copy()).row_major, "the device copy is dense row-major"
        copy_row_major[device](krn.tensor(np.ascontiguousarray(row.T), device=device), out)
        np.testing.assert_array_equal(out.numpy(), row.T)


def test_col_major_accepts_a_transposed_view_and_refuses_a_row_major_array() -> None:
    row = row_major()
    refusal = r"`x` is declared ColMajor, but its layout is axis order \(0, 1\)"
    for device in krn.devices():
        out = krn.tensor(np.zeros((4, 3), np.float32), device=device)
        copy_col_major[device](krn.tensor(row, device=device).T, out)
        np.testing.assert_array_equal(out.numpy(), row.T)
        with pytest.raises(LayoutError, match=refusal) as error:
            copy_col_major[device](
                krn.tensor(row, device=device), krn.tensor(np.zeros((3, 4), np.float32), device=device)
            )
        assert "`x.T.copy().T`" in str(error.value)


def test_aligned_refuses_a_misaligned_host_array_and_accepts_its_copy_on_every_device() -> None:
    view = misaligned()
    refusal = r"`x` is declared Aligned\[16\], but its layout is .*4-byte aligned"
    for device in krn.devices():
        out = krn.tensor(np.zeros((4, 4), np.float32), device=device)
        with pytest.raises(LayoutError, match=refusal) as error:
            copy_aligned[device](view, out)
        assert "`x.copy()`" in str(error.value)
        copy_aligned[device](view.copy(), out)
        np.testing.assert_array_equal(out.numpy(), view)
        copy_aligned[device](krn.tensor(view, device=device), out)
        np.testing.assert_array_equal(out.numpy(), view)


def test_aligned_beyond_the_layout_classes_is_refused_when_the_kernel_is_placed() -> None:
    for device in krn.devices():
        with pytest.raises(ValueError, match=r"Aligned\[32\]: layout classes read alignment up to 16 bytes"):
            copy_aligned_32[device](np.zeros((4, 4), np.float32), np.zeros((4, 4), np.float32))


def test_a_tensor_reports_its_layout_class_and_explain_shows_it_on_every_device() -> None:
    row = row_major()
    for device in krn.devices():
        contiguous = krn.tensor(row, device=device)
        assert contiguous.layout == layout_of(contiguous), str(device)
        assert contiguous.layout.row_major and not contiguous.T.layout.row_major, str(device)
        out = krn.tensor(np.zeros(row.shape, np.float32), device=device)
        explanation = copy_row_major.explain(contiguous, out)
        details = [detail for kind, detail, _ in explanation.decisions if kind == "strides"]
        assert (
            f"x: byte strides {contiguous.view.byte_strides}, offset 0, layout {contiguous.layout.describe()}"
            in details
        )
        assert details and all(", layout " in detail for detail in details), str(device)
