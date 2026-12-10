"""Storage and initialization: a transpose is a view of its base, and `.copy()` owns storage of its own

`krn.tensor` copies a host array in, and `krn.full` allocates a filled array. A transpose `base.T` is a view: it has
the transposed strides, and a kernel that doubles it doubles the base, since both share one storage. `base.T.copy()`
is a dense array of its own, so doubling the copy leaves the base unchanged. `krn.empty` allocates storage on a device
that no kernel has written yet. Not shown: `krn.memory.empty` and `krn.memory.array`, the spellings the item plans,
since `krn.memory` is not importable yet.

Milestone: 1
Topics: views, copies, strides, initialization, storage, factories
Needs: 555_tiles_transpose_and_choose_a_layout
"""

import logging

import numpy as np

import krn
from krn import block, kernel
from krn import types as T

log = logging.getLogger("563_tiles_copy_versus_view_storage")


@kernel
def double(x) -> None:
    rows, cols = block.tile(1), slice(0, 2)
    x[rows, cols] = x[rows, cols] * 2


def main() -> None:
    host = np.arange(6, dtype=np.float32).reshape(2, 3)
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            base = krn.tensor(host, copy=True)
            view = base.T
            assert view.strides == (4, 12), view.strides
            double(view)
            np.testing.assert_array_equal(base.numpy(), 2 * host)

            dense = base.T.copy()
            assert dense.strides == (8, 4), dense.strides
            double(dense)
            np.testing.assert_array_equal(dense.numpy(), 4 * host.T)
            np.testing.assert_array_equal(base.numpy(), 2 * host)

            filled = krn.full((2, 3), 1.5, dtype=T.f32)
            np.testing.assert_array_equal(filled.numpy(), np.full((2, 3), 1.5, np.float32))
            stored = krn.empty((3,), dtype=T.f32)
            assert stored.shape == (3,), stored.shape
            log.info(
                "%s a view doubles its base; a copy owns its storage; krn.full fills and krn.empty allocates", level
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
