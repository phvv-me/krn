"""A returned affine map computes 2 * x + 1 into new storage, and a resident of another device or a short y is refused

`affine` returns a new array of the input's shape, filled by the launch, so `x` keeps its values: [0, 1, -2] gives [1,
3, -3] and the input is unchanged, on every device. The same kernel refuses an argument that lives on the other
device, named by both refs, when the launch picks one device. `add` with a `y` shorter than `x` raises a ShapeError
that names `y` and its length, before any element is written. A returned array that no store fills is refused at
capture. Not shown: the enum-space case of the item; the literal-length case is in example 105.

Milestone: 1
Topics: returned arrays, affine maps, device mismatch, shape refusals, provably unwritten outputs
Needs: 105_language_write_elementwise_array_kernels
"""

import logging

import numpy as np

import krn
from krn import empty_like, items, kernel
from krn import types as T
from krn.errors import CaptureError, PlacementError

log = logging.getLogger("173_language_return_an_affine_map_with_checked_refusals")


@kernel
def affine(x: T.vf32) -> T.vf32:
    out = empty_like(x)
    for i in items(x):
        out[i] = 2 * x[i] + 1
    return out


@kernel
def add(x: T.vf32, y: T.vf32) -> T.vf32:
    out = empty_like(x)
    for i in items(x):
        out[i] = x[i] + y[i]
    return out


@kernel
def never_filled(x: T.vf32) -> T.vf32:
    out = empty_like(x)
    for _i in items(x):
        pass
    return out


def main() -> None:
    values = np.array([0, 1, -2], np.float32)
    devices = tuple(krn.devices())
    for device in devices:
        with device:
            level = f"[device {device.target.arch}]"
            x = krn.tensor(values)
            result = affine(x)
            np.testing.assert_array_equal(result.numpy(), [1, 3, -3])
            np.testing.assert_array_equal(x.numpy(), values)
            log.info("%s affine([0, 1, -2]) = %s; x unchanged", level, result.numpy().tolist())

    gpu, other = devices[0], devices[1]
    try:
        with gpu:
            affine(krn.tensor(values, device=other))
    except PlacementError as error:
        assert gpu.token in str(error) and other.token in str(error), str(error)
        log.info("[inspect] a resident of %s on a launch of %s: refused, both refs named", other.token, gpu.token)
    else:
        raise AssertionError("a resident of another device was accepted")

    try:
        add(np.zeros(4, np.float32), np.zeros(3, np.float32))
    except ValueError as error:
        assert "y.shape[0] is 3" in str(error), str(error)
        log.info("[capture] a shorter y is refused: %s", str(error))
    else:
        raise AssertionError("a shorter y was accepted")

    try:
        never_filled(values)
    except CaptureError as error:
        assert "`out` is never written" in str(error), str(error)
        log.info("[capture] a returned array that no store fills is refused before launch")
    else:
        raise AssertionError("a returned array that is never written was accepted")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
