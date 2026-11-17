"""A kernel returns a tuple of arrays, each with its own storage, and refuses a returned view of its input by name

`pair` returns two arrays that the launch allocates, and each reads back with its own values, so a tuple is two arrays
and not a view of one. The ragged length 1003 is not a multiple of a block, so the last block is partly idle, and a
zero-size input returns an empty pair. Returning a view of the input (`x.T`) is refused at capture, before any launch,
with an error that names `x`.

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

log = logging.getLogger("163_language_return_a_tuple_and_refuse_a_view")


@kernel
def pair(x: T.vf32) -> tuple[T.vf32, T.vf32]:
    plus = empty_like(x)
    doubled = empty_like(x)
    for i in items(x.shape[0]):
        plus[i] = x[i] + 1
        doubled[i] = x[i] * 2
    return plus, doubled


@kernel
def transposed(x: T.mf32) -> T.mf32:
    return x.T


def main() -> None:
    source = np.arange(1003, dtype=np.float32)
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        first, second = pair[device](krn.tensor(source, device=device))
        np.testing.assert_array_equal(first.numpy(), source + 1)
        np.testing.assert_array_equal(second.numpy(), source * 2)
        empty_first, empty_second = pair[device](krn.tensor(np.zeros(0, np.float32), device=device))
        assert empty_first.numpy().shape == (0,) and empty_second.numpy().shape == (0,)
        log.info("%s pair returns two arrays of 1003 floats and two empty arrays", level)

    try:
        transposed(np.arange(6, dtype=np.float32).reshape(2, 3))
    except CaptureError as error:
        assert "`x`" in str(error), str(error)
        log.info("[capture] a returned view of x is refused before launch: %s", str(error).splitlines()[0])
    else:
        raise AssertionError("a returned view of x was accepted")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
