"""
A row of a matrix is a view, not a tensor, so passing one to a helper is refused and the message gives the spelling that
works

`x[i]` on a matrix is a view of one row. A helper that takes a vector cannot receive that view, so the capture refuses
the call at the argument and asks for `x` and the row index `i`, which the helper indexes itself and which works. A
slice of a matrix or a flattened reshape are views too, and each is refused at the expression that makes it, with the
spelling that the rest of the language accepts. Sub-views as first-class values need the view descriptor of #layout-
descriptor and stay refused until then.

Milestone: 1
Topics: views, indexing, refusals with the fix named, helper arguments
Needs: 125_language_view_a_transpose_without_copying
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("157_language_refuse_view_arguments_with_the_fix")


@kernel
def row_total(row: Vector[T.f32]) -> T.f32:
    return row.sum()


@kernel
def sum_row_views(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = row_total(x[i])


@kernel
def sum_row_by_index(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        total = T.f32(0)
        for j in range(x.shape[1]):
            total += x[i, j]
        out[i] = total


@kernel
def slice_as_vector(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0] - 3):
        out[i] = row_total(x[i : i + 4])


def refused(level: str, name: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise a CaptureError whose message holds `fragment`."""
    try:
        launch()
    except CaptureError as error:
        assert fragment in str(error), str(error)
        log.info("%s %s refused at capture: %s", level, name, fragment)
    else:
        raise AssertionError(f"expected CaptureError for {name}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    out = np.zeros(3, np.float32)
    refused(
        level,
        "a row view passed to a vector parameter",
        "pass x and the row index `i` to the helper instead",
        lambda: sum_row_views[device](x, out),
    )
    assert not out.any(), "a refused kernel wrote its output"
    sum_row_by_index[device](x, out)
    np.testing.assert_array_equal(out, x.sum(axis=1))
    log.info("%s passing x and the row index works: %s", level, out.tolist())
    refused(
        level,
        "a slice passed as a vector",
        "a view of `x[i:i + 4]` cannot be passed as a tensor yet",
        lambda: slice_as_vector[device](np.zeros(8, np.float32), np.zeros(4, np.float32)),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
