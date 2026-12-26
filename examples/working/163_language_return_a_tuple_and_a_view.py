"""A kernel returns a tuple of arrays, each with its own storage, and a returned view is a new array

`pair` returns two arrays that the launch allocates, and each reads back with its own values, so a tuple is two arrays
and not a view of one. The ragged length 1003 is not a multiple of a block, so the last block is partly idle, and a
zero-size input returns an empty pair. `transposed` returns `x.T`, a view of its input, and the caller gets a new array
with those values: a later write to the input leaves it as it was. Returning `x` itself is refused at capture, before
any launch, with an error that names `x`, since a kernel returns the arrays it fills.

Milestone: 1
Topics: returned tuples, zero-size arrays, ragged lengths, returned views, refusals
Needs: 105_language_write_elementwise_array_kernels
"""

import logging

import numpy as np

import krn
from krn import empty_like, items, kernel
from krn import types as T
from krn.errors import CaptureError

log = logging.getLogger("163_language_return_a_tuple_and_a_view")


@kernel
def pair(x: T.vf32) -> tuple[T.vf32, T.vf32]:
    plus = empty_like(x)
    doubled = empty_like(x)
    for i in items(x):
        plus[i] = x[i] + 1
        doubled[i] = x[i] * 2
    return plus, doubled


@kernel
def transposed(x: T.mf32) -> T.mf32:
    return x.T


@kernel
def zeroed(x: T.mf32) -> None:
    for i, j in items(x):
        x[i, j] = 0


@kernel
def unchanged(x: T.vf32) -> T.vf32:
    return x


def main() -> None:
    source = np.arange(1003, dtype=np.float32)
    table = np.arange(6, dtype=np.float32).reshape(2, 3)
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            first, second = pair(krn.tensor(source))
            np.testing.assert_array_equal(first.numpy(), source + 1)
            np.testing.assert_array_equal(second.numpy(), source * 2)
            empty_first, empty_second = pair(krn.tensor(np.zeros(0, np.float32)))
            assert empty_first.numpy().shape == (0,) and empty_second.numpy().shape == (0,)
            log.info("%s pair returns two arrays of 1003 floats and two empty arrays", level)

            x = krn.tensor(table)
            turned = transposed(x)
            zeroed(x)
            np.testing.assert_array_equal(turned.numpy(), table.T)
            np.testing.assert_array_equal(x.numpy(), np.zeros_like(table))
            log.info("%s a returned x.T keeps its values after x is written", level)

    try:
        unchanged(source)
    except CaptureError as error:
        assert "`x`" in str(error), str(error)
        log.info("[capture] returning x itself is refused before launch: %s", str(error).splitlines()[0])
    else:
        raise AssertionError("a kernel returned the input it never wrote")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
