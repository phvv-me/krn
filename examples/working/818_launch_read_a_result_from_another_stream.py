"""A host read on another stream returns the producer's final values, and a checked error reaches the caller

A launch returns before the card finishes, and `.numpy()` on its result waits for that work, whichever stream the read
runs on: here the launch is queued on the launch stream and read from a second stream, which returns the final values.
A kernel that raises an uncaught checked error fails the call, and the input keeps its values.

Milestone: 8
Topics: streams, cross-stream reads, checked errors
Needs: 000_baseline_hash_integers_on_a_device
"""

import logging

import numpy as np

import krn
from krn import Vector, empty_like, items, kernel
from krn import types as T

log = logging.getLogger("818_launch_read_a_result_from_another_stream")


@kernel
def add_two(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = x[i] + 2


@kernel
def double_or_fail(x: T.vf32) -> Vector[T.f32]:
    out = empty_like(x)
    for i in items(x):
        if x[i] < 0.0:
            raise ValueError("negative")
        out[i] = x[i] * 2
    return out


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    source = np.arange(300, dtype=np.float32)
    x, out = krn.tensor(source, device=device), krn.empty((300,), dtype=T.f32, device=device)
    add_two(x, out)
    with device.stream():
        np.testing.assert_array_equal(out.numpy(), source + 2)
    log.info("%s a read on a second stream returns the final values of the queued launch", level)

    bad = krn.tensor(np.array([1.0, -1.0, 2.0], np.float32), device=device)
    try:
        double_or_fail(bad)
    except ValueError as error:
        assert "negative" in str(error), str(error)
        log.info("%s an uncaught checked error reaches the caller: %s", level, error)
    else:
        raise AssertionError("a negative input did not raise")
    np.testing.assert_array_equal(bad.numpy(), [1.0, -1.0, 2.0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
