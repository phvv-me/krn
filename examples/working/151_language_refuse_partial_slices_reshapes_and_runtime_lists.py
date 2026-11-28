"""A slice with no upper bound computes, value forms a kernel cannot hold yet are refused by name, and a bounded list
comprehension is accepted

A row of a matrix written with a slice and no upper bound, `x[i, :]`, is the whole row: its sum equals NumPy's on every
device. `reshape` of a tensor is refused. A list built from a runtime length has no length known at capture and is
refused, with the pointer to the forms that work: a Vector, a generator, or a bounded comprehension. A comprehension
over a constant range is accepted and holds its values. `x.T` inside a kernel has no attribute `T`: the transposed
view is taken on the host and read by a kernel as its argument (example 125). Each refusal is checked by its message on
every device.

Milestone: 1
Topics: slices without a bound, reshape refusal, runtime-length lists, bounded comprehensions, transposed views
Needs: 157_language_refuse_view_arguments_with_the_fix
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("151_language_refuse_partial_slices_reshapes_and_runtime_lists")


@kernel
def row_without_bound(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        row = x[i, :]
        out[i] = row.sum()


@kernel
def reshaped(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = x.reshape(-1)[i]


@kernel
def runtime_list(x: Vector[T.f32], n: T.u32, out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        values = [x[j] for j in range(n)]
        out[i] = values[0]


@kernel
def bounded_list(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        values = [x[j] for j in range(4)]
        out[i] = values[1] + values[3]


@kernel
def transposed_in_kernel(x: Matrix[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = x.T[i, 0]


def refused(level: str, name: str, fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise a CaptureError whose message holds `fragment`, before any device write."""
    try:
        launch()
    except CaptureError as error:
        assert fragment in str(error), str(error)
        log.info("%s %s refused: %s", level, name, str(error).splitlines()[0].split(": error: ")[-1][:120])
    else:
        raise AssertionError(f"expected CaptureError for {name}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    matrix = np.arange(6, dtype=np.float32).reshape(2, 3)
    vector = np.array([1, 2, 3, 4, 5], np.float32)
    level = f"[device {device.target.arch}]"
    x = krn.tensor(matrix, device=device)
    sums = krn.zeros(2, dtype=T.f32, device=device)
    row_without_bound[device](x, sums)
    np.testing.assert_array_equal(sums.numpy(), matrix.sum(axis=1))
    log.info("%s x[i, :] without an upper bound is the whole row, summed: %s", level, sums.numpy())
    refused(
        level,
        "x.reshape(-1)",
        "reshape",
        lambda: reshaped[device](x, krn.zeros(2, dtype=T.f32, device=device)),
    )
    refused(
        level,
        "a list of a runtime length",
        "a list needs a length known at capture",
        lambda: runtime_list[device](
            krn.tensor(vector, device=device), np.uint32(3), krn.zeros(2, dtype=T.f32, device=device)
        ),
    )

    out = krn.zeros(2, dtype=T.f32, device=device)
    bounded_list[device](krn.tensor(vector, device=device), out)
    np.testing.assert_array_equal(out.numpy(), np.array([2 + 4, 2 + 4], np.float32))
    log.info("%s a bounded list comprehension over range(4) is accepted: %s", level, out.numpy().tolist())

    refused(
        level,
        "x.T inside a kernel",
        "has no attribute `T`",
        lambda: transposed_in_kernel[device](x, krn.zeros(3, dtype=T.f32, device=device)),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
