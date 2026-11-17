"""Masks are u1: a comparison returns the one-bit type, not a bool

`x[i] >= lo` is a `T.u1`, and `&`, `|` and `~` combine masks as they combine integers. A u1 stores as one byte and
reads back as a NumPy bool, so a mask leaves the card as `np.bool_`. Arithmetic on a u1 wraps like any integer:
`mask + mask` is `False` at two, so a count widens first with `.to(T.u32)`. `.to(T.u1)` keeps the low bit, so 2 becomes
`False`, and a nonzero test is written `!= 0`. `where(mask, x, y)` selects with a mask, and a Python `True` is a u1
constant. A u1 array is written through a parameter: a kernel returns its floats and integers, and a mask is an argument
the host allocates.

Milestone: 1
Topics: u1 masks, comparisons, where, widening a mask
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import empty_like, items, kernel
from krn import types as T
from krn.math import where

log = logging.getLogger("165_language_u1_masks_select_and_count")


@kernel
def band(x: T.vf32, lo: T.f32, hi: T.f32, inside: T.vu1) -> None:
    """The mask of the lanes inside [lo, hi]: two comparisons, combined with `&`."""
    for i in items(x.shape[0]):
        inside[i] = (x[i] >= lo) & (x[i] <= hi)


@kernel
def select(mask: T.vu1, x: T.vf32) -> T.vf32:
    """Keep the lanes the mask holds, and write -1 for the others: `where` takes a u1 condition."""
    out = empty_like(x)
    for i in items(x.shape[0]):
        out[i] = where(mask[i], x[i], -1.0)
    return out


@kernel
def widen(mask: T.vu1, counts: T.vu32) -> None:
    """A count is a sum of widened masks: each u1 becomes a u32 before anything adds it."""
    for i in items(mask.shape[0]):
        counts[i] = mask[i].to(T.u32)


@kernel
def nonzero_and_invert(x: T.vu8, nonzero: T.vu1, zero: T.vu1) -> None:
    """`x != 0` is the u1 of a nonzero test, and `~` inverts a mask, so the zero test is `~nonzero`."""
    for i in items(x.shape[0]):
        nonzero[i] = x[i] != 0
        zero[i] = ~nonzero[i]


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(165)
    x = rng.standard_normal(1000).astype(np.float32)

    inside = np.zeros(x.size, np.bool_)
    band(x, -0.5, 0.75, inside)
    expected = (x >= -0.5) & (x <= 0.75)
    np.testing.assert_array_equal(inside, expected)
    log.info("%s band mask of %d lanes equals numpy's, as np.bool_", level, x.size)

    np.testing.assert_array_equal(select(inside, x).numpy(), np.where(expected, x, -1.0).astype(np.float32))
    log.info("%s where on the mask keeps %d lanes and writes -1 elsewhere", level, int(expected.sum()))

    counts = np.zeros(x.size, np.uint32)
    widen(inside, counts)
    np.testing.assert_array_equal(counts, expected.astype(np.uint32))
    log.info("%s widening the mask counts %d true lanes", level, int(counts.sum()))

    codes = rng.integers(0, 4, 500, dtype=np.uint8)
    nonzero, zero = np.zeros(codes.size, np.bool_), np.zeros(codes.size, np.bool_)
    nonzero_and_invert(codes, nonzero, zero)
    np.testing.assert_array_equal(nonzero, codes != 0)
    np.testing.assert_array_equal(zero, codes == 0)
    log.info("%s x != 0 and ~ agree with numpy on %d bytes", level, codes.size)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
