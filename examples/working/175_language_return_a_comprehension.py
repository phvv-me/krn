"""Return a comprehension: `return [f(v) for v in x]` is an elementwise array with one result per item of `x`

The kernel ends with a comprehension over one array, and the array it returns has that array's length: each `v` is an
item of `x`, the expression is the element, and the launch covers every item, ragged or empty. It is the same as
allocating `out = empty_like(x)`, looping over `items` and storing each element, so the return grammar checks it the
same way. A filter or a second loop is not elementwise, and the kernel `positives` shows that refusal by name. A type
checker reads a list where the signature returns a vector, so the example holds its kernels as text
(`krn.debug.from_text`).

Milestone: 1
Topics: returned arrays, comprehensions, elementwise kernels, refusals
Needs: 105_language_write_elementwise_array_kernels
"""

import logging

import numpy as np

import krn
from krn import debug
from krn.errors import CaptureError

KERNELS = debug.from_text(
    """
    from krn import kernel, math
    from krn import types as T


    @kernel
    def doubled(x: T.vf32) -> T.vf32:
        return [v * 2.0 for v in x]


    @kernel
    def roots_plus_one(x: T.vf32) -> T.vf32:
        return [math.sqrt(v) + 1.0 for v in x]


    @kernel
    def positives(x: T.vf32) -> T.vf32:
        return [v for v in x if v > 0.0]
    """,
    "comprehension_returns",
)

log = logging.getLogger("175_language_return_a_comprehension")


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    x = np.array([0.0, 1.0, 4.0, 9.0], np.float32)
    doubled, roots_plus_one, positives = KERNELS.doubled, KERNELS.roots_plus_one, KERNELS.positives

    np.testing.assert_array_equal(doubled(x).numpy(), 2 * x)
    np.testing.assert_array_equal(roots_plus_one(x).numpy(), np.sqrt(x) + np.float32(1))
    log.info("%s doubled(%s) = %s", level, x.tolist(), doubled(x).numpy().tolist())

    rng = np.random.default_rng(175)
    y = rng.random(1003, dtype=np.float32)
    np.testing.assert_array_equal(doubled(y).numpy(), 2 * y)
    assert doubled(np.zeros(0, np.float32)).numpy().shape == (0,)
    log.info("%s a comprehension over %d floats matches numpy, and an empty array gives an empty array", level, y.size)

    try:
        positives(x)
    except CaptureError as error:
        assert "takes one `for` over one array and no `if`" in str(error), str(error)
        log.info("%s a filter in a comprehension return is refused by name: %s", level, error)
    else:
        raise AssertionError("expected CaptureError for a filtered comprehension return")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
