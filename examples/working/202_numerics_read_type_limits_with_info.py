"""Read the limits of a type with `T.info`, the numbers numpy.finfo and numpy.iinfo give

`T.info(T.f16)` returns a float's limits: `bits`, `max`, `min`, `eps` (the gap from 1 to the next float), `tiny` (the
smallest normal float) and `resolution`. `T.info(T.u8)` returns an integer's: `bits`, `min` and `max`. On the host the
fields are Python numbers, checked here against numpy.finfo and numpy.iinfo. Inside a kernel a field is a weak number:
it adopts the type of whatever it meets, so `x[i] * T.info(x.dtype).eps` scales a float32 by its own epsilon with no
conversion, and the clamp keeps each float32 inside the float16 range.

Milestone: 1
Topics: type limits, weak numbers, finfo and iinfo
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging

import numpy as np

import krn
from krn import empty_like, grid, kernel
from krn import types as T

log = logging.getLogger("202_numerics_read_type_limits_with_info")


@kernel
def clamp_to_float16(x: T.vf32) -> T.vf32:
    """Clip each float32 to the finite float16 range; both bounds are weak numbers from `T.info`."""
    out = empty_like(x)
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = min(max(x[i], -T.info(T.f16).max), T.info(T.f16).max)
    return out


@kernel
def scale_by_epsilon(x: T.vf32) -> T.vf32:
    """Multiply by the epsilon of the argument's own type: `x.dtype` is the float32 of the call."""
    out = empty_like(x)
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] * T.info(x.dtype).eps
    return out


def check_float(krn_type: type[T.FloatingPoint], reference: np.finfo) -> None:
    """Every field of a float's limits equals numpy's, resolution rounded to the type it is spelled in."""
    limits = T.info(krn_type)
    assert limits.bits == reference.bits
    assert limits.max == float(reference.max) and limits.min == float(reference.min)
    assert limits.eps == float(reference.eps) and limits.tiny == float(reference.tiny)
    assert reference.dtype.type(limits.resolution) == reference.resolution


def main() -> None:
    level = f"[device {krn.device().target.arch}]"
    for krn_type, reference in (
        (T.f16, np.finfo(np.float16)),
        (T.f32, np.finfo(np.float32)),
        (T.f64, np.finfo(np.float64)),
    ):
        check_float(krn_type, reference)
    for krn_type, reference in ((T.u8, np.iinfo(np.uint8)), (T.i32, np.iinfo(np.int32))):
        limits = T.info(krn_type)
        assert (limits.bits, limits.min, limits.max) == (reference.bits, int(reference.min), int(reference.max))
    log.info(
        "%s T.info matches numpy.finfo for float16, float32 and float64, and numpy.iinfo for uint8 and int32", level
    )

    x = np.array([1.0, 70000.0, -70000.0, 3.0], dtype=np.float32)
    clamped = clamp_to_float16(x).numpy()
    np.testing.assert_array_equal(clamped, np.clip(x, -65504.0, 65504.0))
    scaled = scale_by_epsilon(x).numpy()
    np.testing.assert_array_equal(scaled, x * np.finfo(np.float32).eps)
    log.info("%s the kernels clamp to %g and scale by float32 eps, as numpy does", level, T.info(T.f16).max)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
