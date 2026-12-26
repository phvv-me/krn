"""A whole array updates in place with `sqrt_()`, and a tile store is the only other way a kernel changes its input

`sqrt_()` on a whole array writes the square roots into the array's own storage, so the NumPy array the caller passed
holds the new values with no store statement. The lesson's literal input, [[0, 1, 4, 9], [16, 25, 36, 49]], is checked
two ways: a separate output receives [[0, 1, 2, 3], [4, 5, 6, 7]] and leaves the input unchanged, and an explicit tile
store changes the input to the same values. Passing the input as the output too is refused by name before the launch,
and the input is left as it was. Not shown: `return x.sqrt()`, the form that returns a new array, which the compiler
does not build yet.

Milestone: 1
Topics: in-place updates, whole arrays, tile stores, output aliasing, refusals
Needs: 120_language_mutate_arrays_and_tiles_with_stores
"""

import logging

import numpy as np

import krn
from krn import block, kernel
from krn import types as T

log = logging.getLogger("168_language_update_a_whole_array_in_place")
LITERAL = [[0, 1, 4, 9], [16, 25, 36, 49]]


@kernel
def sqrt_whole(x: T.vf32) -> None:
    x.sqrt_()


@kernel
def square_root(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1), slice(0, 4)
    out[rows, cols] = x[rows, cols].sqrt()


@kernel
def square_root_inplace(x: T.mf32) -> None:
    rows, cols = block.tile(1), slice(0, 4)
    tile = x[rows, cols]
    tile.sqrt_()
    x[rows, cols] = tile


def main() -> None:
    values = np.arange(4, dtype=np.float32)
    sqrt_whole(values)
    np.testing.assert_array_equal(values, np.sqrt(np.arange(4, dtype=np.float32)))
    log.info("[inspect] sqrt_() on a whole NumPy array updates its storage: %s", values.tolist())

    literal = np.array(LITERAL, np.float32)
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            x = krn.tensor(literal)
            out = krn.empty((2, 4), dtype=T.f32)
            square_root(x, out)
            np.testing.assert_array_equal(out.numpy(), [[0, 1, 2, 3], [4, 5, 6, 7]])
            np.testing.assert_array_equal(x.numpy(), literal)
            square_root_inplace(x)
            np.testing.assert_array_equal(x.numpy(), [[0, 1, 2, 3], [4, 5, 6, 7]])
            log.info(
                "%s separate output [[0, 1, 2, 3], [4, 5, 6, 7]]; the input is unchanged until its tile store", level
            )

    alias = np.array(LITERAL, np.float32)
    try:
        square_root(alias, alias)
    except TypeError as error:
        assert "overlaps" in str(error), str(error)
        log.info("[capture] an output that is the input is refused: %s", str(error))
    else:
        raise AssertionError("an output that aliases the input was accepted")
    np.testing.assert_array_equal(alias, LITERAL)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
