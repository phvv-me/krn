"""A returned array feeds a later launch, and a checked failure in the launch that returns it is delivered before the
array is read

`add_two` returns a new array of `x + 2` and leaves `x` unchanged. Its result feeds a second launch, `add_two` again, so
the chain gives `x + 4` with the first result consumed on the device without a host copy in between. A launch whose
checked division fails reaches the caller with its error and hands back no array, so there is no partial result to read.
Not shown: an output invalidated after a launch that already returned its handle, which needs a failure that surfaces
only at sync.

Milestone: 8
Topics: chained returned arrays, consumption on the device, checked failure before read, inputs unchanged
Needs: 105_language_write_elementwise_array_kernels
"""

import logging

import numpy as np

import krn
from krn import Vector, empty_like, items, kernel
from krn import types as T

log = logging.getLogger("826_launch_chained_results_and_checked_failures")


@kernel
def add_two(x: Vector[T.f32]) -> Vector[T.f32]:
    y = empty_like(x)
    for i in items(x.shape[0]):
        y[i] = x[i] + 2.0
    return y


@kernel
def halve_checked(x: Vector[T.i32], d: Vector[T.i32]) -> Vector[T.i32]:
    y = empty_like(x)
    for i in items(x.shape[0]):
        y[i] = x[i] // d[i]
    return y


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    x = np.array([0, 1, 2], np.float32)
    source = krn.tensor(x, device=device)
    once = add_two[device](source)
    twice = add_two[device](once)  # consumes the first result on the device
    np.testing.assert_array_equal(twice.numpy(), x + 4)
    np.testing.assert_array_equal(source.numpy(), x)
    log.info("%s a returned array feeds a second launch: %s; the input is unchanged", level, twice.numpy().tolist())

    numerator = krn.tensor(np.array([8, -2147483648, 6], np.int32), device=device)
    denominator = krn.tensor(np.array([2, -1, 3], np.int32), device=device)
    try:
        failed = halve_checked[device](numerator, denominator)
        device.sync()
        failed.numpy()
    except OverflowError as error:
        log.info("%s the checked failure reaches the caller at the launch: %s", level, str(error))
    else:
        raise AssertionError("the failed launch returned a result")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
