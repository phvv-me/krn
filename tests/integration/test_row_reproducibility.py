import numpy as np

import krn
from krn import Items, Portable, Reproducibility, Vector, configure, grid, kernel
from krn import types as T
from krn._internals.operation import add_row, operation

ONLY_NATIVE = frozenset({Reproducibility.NATIVE})


@operation
def bump(x: T.i32) -> T.i32:
    return x + 1


def bump_native(x: T.i32) -> T.i32:
    return x + 2


add_row(bump, reproducibility=ONLY_NATIVE)(bump_native)


@kernel
def bump_all(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = bump(x[i])


def test_a_native_row_applies_only_under_native_on_every_device() -> None:
    x = np.arange(64, dtype=np.int32)
    for device in krn.devices():
        with device:
            portable = Portable(targets=(device.target.arch,), dtypes=(T.f32,))
            for mode, want in (
                (Reproducibility.NATIVE, x + 2),
                (Reproducibility.REPEATABLE, x + 1),
                (Reproducibility.PORTABLE, x + 1),
                (Reproducibility.NATIVE, x + 2),
            ):
                out = np.zeros_like(x)
                with configure(reproducibility=mode, portable=portable):
                    bump_all(x, out, launch=Items(x.size))
                np.testing.assert_array_equal(out, want, err_msg=f"{device.target.arch} under {mode}")
