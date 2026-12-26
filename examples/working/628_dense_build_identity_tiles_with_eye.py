"""An identity tile with a diagonal offset: `eye` puts ones where the column is the row plus the offset

`eye(T.f32, n, m, offset=k)` is a register tile with ones where the column is the row plus `offset` and zeros
elsewhere, so offset 1 is the superdiagonal and offset -1 the subdiagonal. A 7 by 7 superdiagonal and a 4 by 6
subdiagonal are stored into output arrays and compared with NumPy's `np.eye` bit for bit, on every device. An address
space that the tile does not take is refused by name at capture; a type checker refuses that call too, so the kernel is
held as text (`krn.debug.from_text`). Not shown: a tile rank other than two, and a tile too
large for the registers, which the example does not construct.

Milestone: 2
Topics: identity tiles, diagonal offsets, rectangular tiles, address spaces
Needs: 625_dense_halve_the_lower_triangle_of_a_tile
"""

import logging

import numpy as np

import krn
from krn import block, debug, eye, kernel
from krn import types as T
from krn.errors import CaptureError

REFUSED = debug.from_text(
    """
    from krn import block, eye, kernel
    from krn import types as T


    @kernel
    def in_global_space(out: T.mf32) -> None:
        tile = eye(T.f32, 4, 4, space="global")
        rows, cols = block.tile(4, 4)
        out[rows, cols] = tile
    """,
    "refused_eye_space",
)

log = logging.getLogger("628_dense_build_identity_tiles_with_eye")


@kernel
def superdiagonal(out: T.mf32) -> None:
    tile = eye(T.f32, 7, 7, offset=1)
    rows, cols = block.tile(7, 7)
    out[rows, cols] = tile


@kernel
def subdiagonal(out: T.mf32) -> None:
    tile = eye(T.f32, 4, 6, offset=-1)
    rows, cols = block.tile(4, 6)
    out[rows, cols] = tile


def main() -> None:
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            upper = krn.empty((7, 7), dtype=T.f32)
            superdiagonal(upper)
            np.testing.assert_array_equal(upper.numpy(), np.eye(7, 7, 1, dtype=np.float32))
            lower = krn.empty((4, 6), dtype=T.f32)
            subdiagonal(lower)
            np.testing.assert_array_equal(lower.numpy(), np.eye(4, 6, -1, dtype=np.float32))
            log.info("%s eye(7, 7, offset=1) and eye(4, 6, offset=-1) agree with np.eye", level)

    try:
        REFUSED.in_global_space(np.zeros((4, 4), np.float32))
    except CaptureError as error:
        assert "space" in str(error), str(error)
        log.info("[capture] an eye tile given an address space is refused: %s", str(error).splitlines()[0])
    else:
        raise AssertionError("eye accepted an address space")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
