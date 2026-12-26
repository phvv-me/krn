"""
A tile conditional selects element by element, replace helpers are masked wheres, and a NaN replacement needs a float

A tile conditional `a if mask else b` on two tiles lowers to one select, and it matches `np.where` bit for bit. The
replace helpers `replace_lt`, `replace_nan` and their kin are shorthands for a masked `where`: `x.replace_lt(4.0, 4.0)`
gives the bits of `where(x < 4.0, 4.0, x)`, and `replace_nan(0.0)` turns the NaNs of a float tile into zeros and keeps
the other values. A replacement of NaN on an integer tile is refused at capture, naming the dtype and the float
conversion to make; a type checker refuses that kernel too, so it is held as text (`krn.debug.from_text`). Not shown:
the typing checks of helper parameters and the stubs of `map` and `where`, which the static checkers run on the typing
harness, not an example.

Milestone: 5
Topics: tile conditionals, select lowering, replace helpers, NaN replacement, integer refusal
Needs: 165_language_u1_masks_select_and_count
"""

import logging

import numpy as np

import krn
from krn import T, block, debug, kernel
from krn.errors import CaptureError

REFUSED = debug.from_text(
    """
    from krn import T, block, kernel


    @kernel
    def replace_nans_in_integers(x: T.mi32, out: T.mi32) -> None:
        rows, cols = block.tile(1, 16)
        out[rows, cols] = x[rows, cols].replace_nan(0)
    """,
    "refused_replace_helpers",
)

log = logging.getLogger("167_language_tile_conditionals_and_replace_helpers")


@kernel
def choose(a: T.mf32, b: T.mf32, mask: T.mu1, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = a[rows, cols] if mask[rows, cols] else b[rows, cols]


@kernel
def replace_below(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols].replace_lt(4.0, 4.0)


@kernel
def replace_nans(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    out[rows, cols] = x[rows, cols].replace_nan(0.0)


def main() -> None:
    rng = np.random.default_rng(167)
    values = rng.uniform(-8.0, 8.0, (4, 16)).astype(np.float32)
    values[0, 3] = np.nan
    other = rng.uniform(-1.0, 1.0, (4, 16)).astype(np.float32)
    mask = rng.integers(0, 2, (4, 16)).astype(bool)
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            out = np.zeros((4, 16), np.float32)
            choose(values, other, mask, out)
            np.testing.assert_array_equal(out, np.where(mask, values, other))
            log.info("%s a tile conditional selects element by element, equal to np.where", level)

            below = np.zeros((4, 16), np.float32)
            replace_below(values, below)
            np.testing.assert_array_equal(below, np.where(values < 4.0, 4.0, values).astype(np.float32))
            log.info("%s replace_lt(4.0, 4.0) gives the bits of where(x < 4.0, 4.0, x)", level)

            cleaned = np.zeros((4, 16), np.float32)
            replace_nans(values, cleaned)
            np.testing.assert_array_equal(cleaned, np.where(np.isnan(values), 0.0, values).astype(np.float32))
            assert cleaned[0, 3] == 0.0 and not np.isnan(cleaned).any()
            log.info("%s replace_nan(0.0) turns the NaN into 0.0 and keeps the other values", level)

    try:
        REFUSED.replace_nans_in_integers(np.zeros((4, 16), np.int32), np.zeros((4, 16), np.int32))
    except CaptureError as error:
        assert "replace_nan" in str(error) and "to(T.f32)" in str(error), str(error)
        log.info("[inspect] replace_nan on an i32 tile is refused: %s", error)
    else:
        raise AssertionError("replace_nan on an integer tile was accepted")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
