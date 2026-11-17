"""Return a mask: a kernel returns a `u1` array, stored one byte per element, which reads back as a NumPy bool

A returned array takes the element type of its `empty_like` or `empty` call, so `out = empty_like(x, dtype=T.u1)` is an
array of masks. Each store writes the comparison's one-bit result, and the host reads the array as `np.bool_`, the same
type as the mask parameter of example 165. Several masks combine with `&` before they are stored, and an empty input
gives an empty mask.

Milestone: 1
Topics: u1 returns, masks, comparisons, returned arrays
Needs: 165_language_u1_masks_select_and_count
"""

import logging

import numpy as np

import krn
from krn import empty_like, items, kernel
from krn import types as T

log = logging.getLogger("190_language_return_a_mask")


@kernel
def positive(x: T.vf32) -> T.vu1:
    out = empty_like(x, dtype=T.u1)
    for i in items(x.shape[0]):
        out[i] = x[i] > 0.0
    return out


@kernel
def window(x: T.vf32) -> T.vu1:
    out = empty_like(x, dtype=T.u1)
    for i in items(x.shape[0]):
        out[i] = (x[i] > -1.0) & (x[i] < 1.0)
    return out


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    rng = np.random.default_rng(190)
    x = rng.standard_normal(1003).astype(np.float32)  # not a multiple of the block, so the last block is ragged

    mask = positive(x).numpy()
    assert mask.dtype == np.bool_, mask.dtype
    np.testing.assert_array_equal(mask, x > 0)
    log.info("%s positive() returns a np.bool_ mask of %d lanes that matches numpy", level, mask.size)

    np.testing.assert_array_equal(window(x).numpy(), (x > -1) & (x < 1))
    log.info("%s window() combines two comparisons with & and returns the mask", level)

    assert positive(np.zeros(0, np.float32)).numpy().shape == (0,)
    log.info("%s an empty input gives an empty mask", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
