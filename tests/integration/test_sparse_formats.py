"""CSR and COO sparse matrices on every device `krn.devices()` lists, against Python integers (feature-coverage S1).

Values are integers in [-4, 4] held in float32, so every product and sum is exact and each check is bitwise. Shapes are
1, 15, 16 and 17 rows and columns, with empty rows, a matrix whose every row is empty and a matrix with one dense row.
Duplicates follow the scipy policy (manager ruling, 2026-11-13): a COO duplicate triple is summed into its row, and a
CSR row with a duplicate column sums every stored entry of that row in the operations. An index or row pointer that is
out of range, or an indptr that decreases, raises IndexError naming it at the checked forms (manager ruling,
2026-11-13): the host builders on upload, and validate() on a structure made from raw device arrays. Launches trust raw
structures and check none of them (performance first), so the spmv products are not asserted on an invalid structure;
one case documents that. The validate() rows are red until lang's device check raises (D11); the host rows pass (D12
host side). ELL is not built.
"""

import re
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

import krn
from krn import types as T
from krn.linalg.sparse import Coo, Csr, spmv, spmv_coo
from krn.linalg.sparse_build import coo, csr, csr_from_triples, floats, indices
from krn.runtime.api import Device
from krn.types import u32
from tests.helpers.named_refusals import ran

SIZES = (1, 15, 16, 17)


def dense_matrix(rows: int, columns: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.integers(-4, 5, size=(rows, columns)).astype(np.float32)
    return matrix * (rng.random((rows, columns)) < 0.4)


def vector(columns: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(-4, 5, size=columns).astype(np.float32)


def exact_product(dense: np.ndarray, x: np.ndarray) -> np.ndarray:
    """dense times x in Python integers, one entry per row."""
    return np.array([sum(int(a) * int(b) for a, b in zip(row, x, strict=True)) for row in dense], np.float32)


def special_matrices() -> dict[str, np.ndarray]:
    every_row_empty = np.zeros((17, 5), np.float32)
    one_dense_row = np.zeros((17, 16), np.float32)
    one_dense_row[9] = np.arange(16, dtype=np.float32) - 8
    last_row_only = np.zeros((16, 15), np.float32)
    last_row_only[15] = 3
    return {
        "every row empty": every_row_empty,
        "one dense row": one_dense_row,
        "only the last row stored": last_row_only,
    }


@pytest.mark.parametrize("columns", SIZES)
@pytest.mark.parametrize("rows", SIZES)
def test_csr_spmv_is_exact_on_every_device(rows: int, columns: int) -> None:
    dense, x = dense_matrix(rows, columns, seed=10 * rows + columns), vector(columns, seed=columns)
    want = exact_product(dense, x)
    for device in krn.devices():
        y = krn.zeros(rows, dtype=T.f32, device=device)
        spmv(csr(device, dense), floats(device, x), y)
        np.testing.assert_array_equal(y.numpy(), want, err_msg=f"{rows} by {columns} on {device}")


@pytest.mark.parametrize("columns", SIZES)
@pytest.mark.parametrize("rows", SIZES)
def test_coo_spmv_is_exact_on_every_device(rows: int, columns: int) -> None:
    dense, x = dense_matrix(rows, columns, seed=10 * rows + columns), vector(columns, seed=columns)
    want = exact_product(dense, x)
    for device in krn.devices():
        y = krn.zeros(rows, dtype=T.f32, device=device)
        spmv_coo(coo(device, dense), floats(device, x), y)
        np.testing.assert_array_equal(y.numpy(), want, err_msg=f"{rows} by {columns} on {device}")


@pytest.mark.parametrize("name", list(special_matrices()))
def test_special_shapes_are_exact_in_both_formats_on_every_device(name: str) -> None:
    dense = special_matrices()[name]
    x = vector(dense.shape[1], seed=7)
    want = exact_product(dense, x)
    for device in krn.devices():
        y = krn.zeros(dense.shape[0], dtype=T.f32, device=device)
        spmv(csr(device, dense), floats(device, x), y)
        np.testing.assert_array_equal(y.numpy(), want, err_msg=f"csr, {name}, on {device}")
        y = krn.zeros(dense.shape[0], dtype=T.f32, device=device)
        spmv_coo(coo(device, dense), floats(device, x), y)
        np.testing.assert_array_equal(y.numpy(), want, err_msg=f"coo, {name}, on {device}")


def test_csr_duplicate_columns_in_one_row_are_summed_on_every_device() -> None:
    """Row 0 holds column 2 twice (1 and 2) and column 5 once (4): (1 + 2) * 3 + 4 * 2 = 17."""
    x = np.array([0, 0, 3, 0, 0, 2], np.float32)
    for device in krn.devices():
        a = Csr(
            values=floats(device, np.array([1, 2, 4], np.float32)),
            rows=u32(1),
            columns=u32(6),
            indptr=indices(device, np.array([0, 3], np.uint32)),
            indices=indices(device, np.array([2, 2, 5], np.uint32)),
        )
        y = krn.zeros(1, dtype=T.f32, device=device)
        spmv(a, floats(device, x), y)
        np.testing.assert_array_equal(y.numpy(), np.array([17], np.float32), err_msg=f"on {device}")


def test_coo_duplicate_triples_are_summed_into_their_row_on_every_device() -> None:
    """Triples (0, 2, 1), (0, 2, 2) and (1, 5, 4) against x: row 0 gets 3 + 6 = 9, row 1 gets 8."""
    x = np.array([0, 0, 3, 0, 0, 2], np.float32)
    for device in krn.devices():
        a = Coo(
            values=floats(device, np.array([1, 2, 4], np.float32)),
            row_indices=indices(device, np.array([0, 0, 1], np.uint32)),
            column_indices=indices(device, np.array([2, 2, 5], np.uint32)),
            rows=u32(2),
            columns=u32(6),
        )
        y = krn.zeros(2, dtype=T.f32, device=device)
        spmv_coo(a, floats(device, x), y)
        np.testing.assert_array_equal(y.numpy(), np.array([9, 8], np.float32), err_msg=f"on {device}")


def _run[**P](device: Device, launch: Callable[P, object], *arguments: P.args, **keywords: P.kwargs) -> None:
    """One launch, settled, so a failure inside the device work surfaces inside the caller's try block."""
    launch(*arguments, **keywords)
    device.sync()


NOT_RUN = "not run"  # what _validate_error returns where the CPU refuses the check by name: counted, never a pass


def _validate_error(device: Device, structure: Csr | Coo) -> str:
    """The message of the IndexError that the device's validate() raises on `structure`, "" when it returns without one,
    or NOT_RUN where the CPU refuses the check by name."""
    try:
        completed = ran(device, structure.validate)
    except IndexError as error:
        return str(error)
    return "" if completed else NOT_RUN


def test_a_column_index_out_of_range_raises_at_validate_on_every_device() -> None:
    """Column 4 of a 4-column matrix, built from raw device arrays: validate() must raise IndexError naming the index.
    The host builder refuses the same index on upload (see the host case below); the launch does not check it."""
    for device in krn.devices():
        a = Csr(
            values=floats(device, np.array([1, 2], np.float32)),
            rows=u32(2),
            columns=u32(4),
            indptr=indices(device, np.array([0, 1, 2], np.uint32)),
            indices=indices(device, np.array([1, 4], np.uint32)),
        )
        message = _validate_error(device, a)
        if message == NOT_RUN:
            continue
        assert message, f"validate() returned without raising for column 4 of 4 on {device}"
        assert "4" in message, f"validate() did not name the index: {message!r} on {device}"


def test_a_row_pointer_past_the_stored_entries_raises_at_validate_on_every_device() -> None:
    """indptr[2] is 3 but only two entries are stored: validate() must raise IndexError, so no checked launch reads
    values[2]."""
    for device in krn.devices():
        a = Csr(
            values=floats(device, np.array([1, 2], np.float32)),
            rows=u32(2),
            columns=u32(4),
            indptr=indices(device, np.array([0, 1, 3], np.uint32)),
            indices=indices(device, np.array([1, 2], np.uint32)),
        )
        message = _validate_error(device, a)
        if message == NOT_RUN:
            continue
        assert message, f"validate() returned without raising for indptr past the entries on {device}"


def test_a_nonmonotone_indptr_raises_at_validate_on_every_device() -> None:
    """indptr decreases from 2 to 1: the row extents are not a partition of the stored entries, so validate() must raise
    IndexError naming the row."""
    for device in krn.devices():
        a = Csr(
            values=floats(device, np.array([1, 2], np.float32)),
            rows=u32(2),
            columns=u32(4),
            indptr=indices(device, np.array([0, 2, 1], np.uint32)),
            indices=indices(device, np.array([1, 2], np.uint32)),
        )
        message = _validate_error(device, a)
        if message == NOT_RUN:
            continue
        assert message, f"validate() returned without raising for a decreasing indptr on {device}"


def test_a_coo_row_index_out_of_range_raises_at_validate_on_every_device() -> None:
    """Row 3 of a 2-row matrix, built from raw device arrays: Coo.validate() must raise IndexError naming the entry."""
    for device in krn.devices():
        a = Coo(
            values=floats(device, np.array([1, 2], np.float32)),
            row_indices=indices(device, np.array([0, 3], np.uint32)),
            column_indices=indices(device, np.array([0, 1], np.uint32)),
            rows=u32(2),
            columns=u32(2),
        )
        message = _validate_error(device, a)
        if message == NOT_RUN:
            continue
        assert message, f"Coo.validate() returned without raising for row 3 of 2 on {device}"


def test_an_unvalidated_structure_is_trusted_by_a_launch_and_its_product_is_not_asserted() -> None:
    """The trust contract as a case, documented as no guarantee (manager ruling, 2026-11-13): a launch does not validate
    a structure built from raw device arrays, and validate() is the way to check one. So the product of column 4 of 4
    is not asserted. Exactly two outcomes are accepted: a completed launch (GPUs: no guarantee), or the named IndexError
    the CPU's checked lowering raises, which must name the index, the axis, the tensor and its extent. Any other
    exception fails the case."""
    for device in krn.devices():
        a = Csr(
            values=floats(device, np.array([1, 2], np.float32)),
            rows=u32(2),
            columns=u32(4),
            indptr=indices(device, np.array([0, 1, 2], np.uint32)),
            indices=indices(device, np.array([1, 4], np.uint32)),
        )
        x, y = floats(device, np.array([1, 2, 3, 4], np.float32)), krn.zeros(2, dtype=T.f32, device=device)
        try:
            ran(device, partial(_run, device, spmv, a, x, y))
        except IndexError as error:
            assert re.search(r"index 4 .*axis 0 of `x` with extent 4", str(error)), (device, str(error))


@pytest.mark.parametrize("column", [-1, 4], ids=["negative", "past the columns"])
def test_a_host_column_index_out_of_range_raises_by_name_instead_of_wrapping(column: int) -> None:
    """The host builder casts indices to uint32, so -1 becomes 4294967295 without a word; it must raise IndexError."""
    with pytest.raises(IndexError, match=str(column)):
        csr_from_triples(2, 4, np.array([0, 1]), np.array([1, column]), np.array([1.0, 2.0], np.float32))
