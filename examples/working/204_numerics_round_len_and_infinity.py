"""`round` keeps the float type, `len` reads an extent, and `math.inf` is a kernel constant

`round(x)` rounds a float to the nearest integer, ties to even, and returns a float, as numpy.round does, so
`round(2.5)` is 2.0. `len(x)` is the first extent of a tensor, so `items(len(x))` sizes a loop with no host integer.
`math.inf` and `-math.inf` are float constants a kernel may use: here they mark the sign of each lane, and a running
maximum starts from `-math.inf` so that the first element always wins.

Milestone: 2
Topics: round, len, math.inf, sign of infinity
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import empty_like, items, kernel, math
from krn import types as T

log = logging.getLogger("204_numerics_round_len_and_infinity")


@kernel
def round_each(x: T.vf32) -> T.vf32:
    """Each lane rounds to the nearest integer, ties to even, and keeps its float32 type."""
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = round(x[i])
    return out


@kernel
def reversed_lanes(x: T.vf32) -> T.vf32:
    """`len(x)` is the extent, so `x[len(x) - 1 - i]` reads each lane from the far end."""
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = x[len(x) - 1 - i]
    return out


@kernel
def sign_of_infinity(x: T.vf32) -> T.vf32:
    """Positive lanes map to +inf, the others to -inf: the two infinities are kernel constants."""
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = math.inf if x[i] > 0.0 else -math.inf
    return out


@kernel
def running_maximum(x: T.vf32, out: T.vf32) -> None:
    """The maximum of each prefix, in one thread: the running value starts at -math.inf, so the first element wins."""
    for _ in items(1):
        peak = -math.inf
        for k in range(x.shape[0]):
            peak = math.max(peak, x[k])
            out[k] = peak


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(204)
    x = (rng.standard_normal(1000) * 5).astype(np.float32)
    x[:4] = [2.5, -2.5, 0.5, -0.5]

    np.testing.assert_array_equal(round_each(x).numpy(), np.round(x))
    log.info("%s round keeps float32 and rounds ties to even, as numpy.round does", level)

    np.testing.assert_array_equal(reversed_lanes(x).numpy(), x[::-1])
    log.info("%s len(x) indexes %d lanes from the far end, as numpy's x[::-1]", level, x.size)

    np.testing.assert_array_equal(sign_of_infinity(x).numpy(), np.where(x > 0.0, np.inf, -np.inf).astype(np.float32))
    log.info("%s math.inf and -math.inf mark the sign of %d lanes", level, x.size)

    running = np.zeros(x.size, np.float32)
    running_maximum(x, running)
    np.testing.assert_array_equal(running, np.maximum.accumulate(x))
    log.info("%s the running maximum from -math.inf equals numpy.maximum.accumulate", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
