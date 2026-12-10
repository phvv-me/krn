"""Named specialization: a kernel argument picks the code, and a partial binds its constants

`transform` takes a device function as `fn`, and `passes` is an int the compiler keys as a constant, so each function
and each `passes` is its own specialization of the one kernel. The caller names the function as a value, `fn=square`,
and binds a number with `functools.partial`: a Python number is a constant of the body, so `scale` with `factor=2.0` and
with `factor=5.0` are two specializations. The array contents change between calls and reuse the compiled code. Every
result matches NumPy in float32, since each operation rounds once, as NumPy does.

Milestone: 1
Topics: kernel arguments, partial, constants, specialization
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import functools
import logging

import numpy as np

import krn
from krn import Kernel, empty_like, items, kernel, static_assert
from krn import types as T

log = logging.getLogger("155_language_name_a_specialization")


@kernel
def square(v: T.f32) -> T.f32:
    return v * v


@kernel
def scale(v: T.f32, factor):
    """`factor` is unannotated: the partial binds a Python number, which the body reads as a constant of its kind."""
    return v * factor


@kernel
def transform(x, fn: Kernel[[T.f32], T.f32], passes: int = 1) -> T.vf32:
    """Apply `fn` to each element `passes` times, so `passes=0` returns a copy of x."""
    static_assert(passes >= 0, "passes must be nonnegative")
    y = empty_like(x)
    for i in items(x):
        value = x[i]
        for _ in range(passes):
            value = fn(value)
        y[i] = value
    return y


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 1.5, 1000).astype(np.float32)

    squared_twice = transform(x, fn=square, passes=2).numpy()
    np.testing.assert_array_equal(squared_twice, (x * x) * (x * x))

    doubled = transform(x, fn=functools.partial(scale, factor=2.0)).numpy()
    np.testing.assert_array_equal(doubled, x * np.float32(2.0))

    quintupled = transform(x, fn=functools.partial(scale, factor=5.0)).numpy()
    np.testing.assert_array_equal(quintupled, x * np.float32(5.0))

    unchanged = transform(x, fn=square, passes=0).numpy()
    np.testing.assert_array_equal(unchanged, x)

    fresh = rng.uniform(0.5, 1.5, 1000).astype(np.float32)  # new contents reuse the specialization of `square`
    np.testing.assert_array_equal(transform(fresh, fn=square, passes=2).numpy(), (fresh * fresh) * (fresh * fresh))
    log.info("%s transform agrees with numpy for two functions, two constants and a reused specialization", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
