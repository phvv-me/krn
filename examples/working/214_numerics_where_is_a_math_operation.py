"""`where` is a `krn.math` operation: one definition, selects over vectors and tiles, and no name at the package root

`where` is defined once, in `krn.math`, with overloads for a scalar, a tile and a tensor condition. The package root
does not export it, so the name a program reads says where the operation lives, and `krn.math.where` is the object a
program imports. A select over a vector and a leaky select over a tile of a matrix both match NumPy on every device.

Milestone: 1
Topics: krn.math as the home of where, the root without it, selects over vectors and tiles
Needs: 165_language_u1_masks_select_and_count
"""

import logging

import numpy as np

import krn
from krn import Items, block, items, kernel
from krn import math as kmath
from krn import types as T
from krn.math import where

log = logging.getLogger("214_numerics_where_is_a_math_operation")


@kernel
def relu_select(x: T.vf32, out: T.vf32) -> None:
    for i in items(x):
        out[i] = where(x[i] > 0.0, x[i], 0.0)


@kernel
def leaky_tile(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 8)
    tile = x[rows, cols]
    out[rows, cols] = where(tile > 0.0, tile * 0.5, tile * 0.01)


def main() -> None:
    assert kmath.where is where and "where" in kmath.__all__, kmath.__all__
    assert "where" not in krn.__all__ and not hasattr(krn, "where")
    name = "where"
    try:
        getattr(krn, name)
    except AttributeError as error:
        log.info("[inspect] the root has no where: %s", error)
    else:
        raise AssertionError("krn still exports where at the root")

    values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -4.0, 5.0], np.float32)
    matrix = np.arange(-8, 8, dtype=np.float32).reshape(2, 8) * 0.25
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            x = krn.tensor(values)
            out = krn.zeros(8, dtype=T.f32)
            relu_select(x, out, launch=Items(8))
            np.testing.assert_array_equal(out.numpy(), np.where(values > 0.0, values, 0.0).astype(np.float32))
            log.info("%s where over a vector: %s", level, out.numpy().tolist())

            m = krn.tensor(matrix)
            grid_out = krn.zeros((2, 8), dtype=T.f32)
            leaky_tile(m, grid_out)
            expected = np.where(matrix > 0.0, matrix * 0.5, matrix * 0.01).astype(np.float32)
            np.testing.assert_allclose(grid_out.numpy(), expected, rtol=1e-6, atol=0.0)
            log.info(
                "%s where over a tile: max abs error %.1e", level, float(np.abs(grid_out.numpy() - expected).max())
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
