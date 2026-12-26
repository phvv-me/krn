"""A slice with no upper bound computes, value forms a kernel cannot hold yet are refused by name, and a bounded list
comprehension is accepted

A row of a matrix written with a slice and no upper bound, `x[i, :]`, is the whole row: its sum equals NumPy's on every
device. `reshape` of a tensor is refused. A list built from a runtime length has no length known at capture and is
refused, with the pointer to the forms that work: a Vector, a generator, or a bounded comprehension. A comprehension
over a constant range is accepted and holds its values. `x.T` is a factor of a product inside a kernel, as in
`x[i, :] @ k.T`, and an element of it is one of `x`: `x.T[i, 0]` is `x[0, i]`. Each refusal is checked by its message
on every device.

Milestone: 1
Topics: slices without a bound, reshape refusal, runtime-length lists, bounded comprehensions, transposed views
Needs: 157_language_refuse_view_arguments_with_the_fix
"""

import logging

import numpy as np

import krn
from krn import items, kernel, testing
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("151_language_refuse_partial_slices_reshapes_and_runtime_lists")


@kernel
def row_without_bound(x: T.mf32, out: T.vf32) -> None:
    for i in items(out):
        row = x[i, :]
        out[i] = row.sum()


@kernel
def reshaped(x: T.mf32, out: T.vf32) -> None:
    for i in items(out):
        out[i] = x.reshape(-1)[i]


@kernel
def runtime_list(x: T.vf32, n: T.u32, out: T.vf32) -> None:
    for i in items(out):
        values = [x[j] for j in range(n)]
        out[i] = values[0]


@kernel
def bounded_list(x: T.vf32, out: T.vf32) -> None:
    for i in items(out):
        values = [x[j] for j in range(4)]
        out[i] = values[1] + values[3]


@kernel
def transposed_in_kernel(x: T.mf32, out: T.vf32) -> None:
    for i in items(out):
        out[i] = x.T[i, 0]


@testing.on_each_device
def main(device: krn.host.Device) -> None:
    with device:
        matrix = np.arange(6, dtype=np.float32).reshape(2, 3)
        vector = np.array([1, 2, 3, 4, 5], np.float32)
        level = f"[device {device.target.arch}]"
        x = krn.tensor(matrix)
        sums = krn.zeros(2, dtype=T.f32)
        row_without_bound(x, sums)
        np.testing.assert_array_equal(sums.numpy(), matrix.sum(axis=1))
        log.info("%s x[i, :] without an upper bound is the whole row, summed: %s", level, sums.numpy())
        with testing.refuses(CaptureError, "reshape"):
            reshaped(x, krn.zeros(2, dtype=T.f32, device=device))
        with testing.refuses(CaptureError, "a list needs a length known at capture"):
            runtime_list(krn.tensor(vector, device=device), np.uint32(3), krn.zeros(2, dtype=T.f32, device=device))

        out = krn.zeros(2, dtype=T.f32)
        bounded_list(krn.tensor(vector), out)
        np.testing.assert_array_equal(out.numpy(), np.array([2 + 4, 2 + 4], np.float32))
        log.info("%s a bounded list comprehension over range(4) is accepted: %s", level, out.numpy().tolist())

        column = krn.zeros(3, dtype=T.f32)
        transposed_in_kernel(x, column)
        np.testing.assert_array_equal(column.numpy(), matrix[0])
        log.info("%s x.T[i, 0] is x[0, i]: %s", level, column.numpy())


if __name__ == "__main__":
    main()
