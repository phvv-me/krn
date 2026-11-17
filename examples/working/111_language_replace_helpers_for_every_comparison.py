"""The replace helpers for every comparison, and the in-place twin of one, give the bits of the masked `where` they name

`x.replace_op(t, v)` means `where(x op t, v, x)` for `op` in lt, le, gt, ge, eq and ne, named after Python's operators.
Each helper is checked bit for bit against NumPy's `where` on a tile of values that hits the threshold exactly, so a
helper that used the wrong comparison fails on the equal element. `replace_lt_` is the in-place twin of `replace_lt`: it
changes the tile it is called on, and the stored result equals the out-of-place helper. The example runs on every device
the session lists.

Milestone: 1
Topics: replace helpers, every comparison, equality at the threshold, in-place twin, bits against where
Needs: 167_language_tile_conditionals_and_replace_helpers
"""

import logging

import numpy as np

import krn
from krn import block, kernel
from krn import types as T

log = logging.getLogger("111_language_replace_helpers_for_every_comparison")

THRESHOLD = 4.0


@kernel
def replace_each(x: T.mf32, lt: T.mf32, le: T.mf32, gt: T.mf32, ge: T.mf32, eq: T.mf32, ne: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    lt[rows, cols] = x[rows, cols].replace_lt(4.0, 9.0)
    le[rows, cols] = x[rows, cols].replace_le(4.0, 9.0)
    gt[rows, cols] = x[rows, cols].replace_gt(4.0, 9.0)
    ge[rows, cols] = x[rows, cols].replace_ge(4.0, 9.0)
    eq[rows, cols] = x[rows, cols].replace_eq(4.0, 9.0)
    ne[rows, cols] = x[rows, cols].replace_ne(4.0, 9.0)


@kernel
def replace_in_place(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    tile = x[rows, cols]
    tile.replace_lt_(4.0, 4.0)
    out[rows, cols] = tile


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    rng = np.random.default_rng(3)
    values = rng.integers(0, 9, (2, 16)).astype(np.float32)  # integers, so the threshold 4.0 is hit exactly
    values[0, 0] = THRESHOLD
    level = f"[device {device.target.arch}]"
    outs = [krn.zeros((2, 16), dtype=T.f32, device=device) for _ in range(6)]
    replace_each[device](krn.tensor(values, device=device), *outs)
    references = [
        np.where(values < THRESHOLD, 9.0, values),
        np.where(values <= THRESHOLD, 9.0, values),
        np.where(values > THRESHOLD, 9.0, values),
        np.where(values >= THRESHOLD, 9.0, values),
        np.where(values == THRESHOLD, 9.0, values),
        np.where(values != THRESHOLD, 9.0, values),
    ]
    for name, out, reference in zip(("lt", "le", "gt", "ge", "eq", "ne"), outs, references, strict=True):
        np.testing.assert_array_equal(out.numpy(), reference.astype(np.float32), err_msg=name)
    log.info("%s replace_lt, le, gt, ge, eq and ne equal np.where bit for bit", level)

    out = krn.zeros((2, 16), dtype=T.f32, device=device)
    replace_in_place[device](krn.tensor(values, device=device), out)
    np.testing.assert_array_equal(out.numpy(), np.where(values < THRESHOLD, THRESHOLD, values).astype(np.float32))
    log.info("%s the in-place twin replace_lt_ stores the same bits as replace_lt", level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
