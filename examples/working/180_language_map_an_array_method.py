"""Map an array: `x.map(f)` is the comprehension `[f(v) for v in x]`, and maps chain into one loop

`map` takes a device function, a math name or a lambda, and applies it to each item. A chain such as `x.map(f).map(g)`
is one loop, with `g` applied to the result of `f` in the same pass, so the chain writes one array and reads `x` once.
The kernel `root_of_quadruple` chains a lambda with a math name; `shift_then_root` maps a @kernel helper.

Milestone: 1
Topics: map, chains, lambdas, helper kernels, returned arrays
Needs: 175_language_return_a_comprehension
"""

import logging

import numpy as np

import krn
from krn import kernel, math
from krn import types as T

log = logging.getLogger("180_language_map_an_array_method")


@kernel
def shift(v: T.f32) -> T.f32:
    return v + 1.0


@kernel
def root(x: T.vf32) -> T.vf32:
    return x.map(math.sqrt)


@kernel
def root_of_quadruple(x: T.vf32) -> T.vf32:
    return x.map(lambda v: v * 4.0).map(math.sqrt)


@kernel
def shift_then_root(x: T.vf32) -> T.vf32:
    return x.map(shift).map(math.sqrt)


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(180)
    x = rng.random(1003, dtype=np.float32) * np.float32(100)  # not a multiple of the block, so the last block is ragged

    np.testing.assert_array_equal(root(x).numpy(), np.sqrt(x))
    np.testing.assert_array_equal(root_of_quadruple(x).numpy(), np.sqrt(x * np.float32(4)))
    np.testing.assert_array_equal(shift_then_root(x).numpy(), np.sqrt(x + np.float32(1)))
    log.info("%s map, a chain of two maps, and a helper kernel in a map match numpy on %d floats", level, x.size)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
